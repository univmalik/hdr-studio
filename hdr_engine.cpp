// NVIDIA D3D11 decode -> FP16 Rec.2020 master -> scRGB preview / P010 NVENC.
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>
#include <cstring>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_d3d11va.h>
#include <libavutil/opt.h>
}
using Microsoft::WRL::ComPtr;
namespace py=pybind11;
static void avcheck(int e,const char *at) { if(e<0){char b[256];av_strerror(e,b,sizeof(b));throw std::runtime_error(std::string(at)+": "+b);} }
static void dxcheck(HRESULT h,const char *at) {if(FAILED(h))throw std::runtime_error(std::string(at)+" (HRESULT "+std::to_string((unsigned long)h)+")");}
static AVPixelFormat choose(AVCodecContext*,const AVPixelFormat *p){for(;*p!=AV_PIX_FMT_NONE;++p)if(*p==AV_PIX_FMT_D3D11)return *p;return AV_PIX_FMT_NONE;}
#include "native_film.h"
class Decoder {
    FilmRenderer film;
    bool master_valid=false;
    ComPtr<ID3D11Device> dev;ComPtr<ID3D11DeviceContext> ctx;
    AVBufferRef *hw=nullptr;AVFormatContext *input=nullptr;AVCodecContext *dec=nullptr;AVPacket *packet=nullptr;AVFrame *frame=nullptr;
    int stream=-1;bool eof=false,dirty=true,configured=false,dlog_ready=false;
    long long decoded=0,exported=0,readbacks=0;
    ComPtr<IDXGISwapChain1> chain;ComPtr<ID3D11RenderTargetView> backview;
    ComPtr<ID3D11VertexShader> vs;ComPtr<ID3D11PixelShader> gradeps,previewps,yps,uvps;
    ComPtr<ID3D11SamplerState> sampler;ComPtr<ID3D11Buffer> constants;
    ComPtr<ID3D11Texture2D> source_tex,master_tex;ComPtr<ID3D11RenderTargetView> master_rtv;
    ComPtr<ID3D11ShaderResourceView> yview,uvview,curveview,master_view;ComPtr<ID3D11Texture1D> curve_tex;
    HWND hwnd=nullptr;UINT ow=0,oh=0,mw=0,mh=0;bool hdr=false;int scale=1;
    double view_zoom=1,view_x=.5,view_y=.5;bool native_pixels=false;
    struct Config {int profile=1,tenbit=1;float uvscale[2]={1,1};float grade[12]={0,0,1,1,0,0,0,0,0,6500,0,0};float matrix[12]={1,0,0,0,0,1,0,0,0,0,1,0};float texel[2]={0,0};int bypass=0,hdr=1;float preview[4]={0,0,1,1};} cfg;
    AVFormatContext *output=nullptr;AVCodecContext *enc=nullptr;AVBufferRef *encode_frames=nullptr;AVStream *outstream=nullptr;AVRational rate{0,1};
    void cleanup_export(){avcodec_free_context(&enc);av_buffer_unref(&encode_frames);if(output){if(output->pb)avio_closep(&output->pb);avformat_free_context(output);output=nullptr;}outstream=nullptr;}
    void cleanup(){cleanup_export();av_frame_free(&frame);av_packet_free(&packet);avcodec_free_context(&dec);avformat_close_input(&input);av_buffer_unref(&hw);}
    void back_target(){ComPtr<ID3D11Texture2D> t;dxcheck(chain->GetBuffer(0,IID_PPV_ARGS(&t)),"Swapchain buffer");dxcheck(dev->CreateRenderTargetView(t.Get(),nullptr,&backview),"Backbuffer view");}
    void unbind(){ID3D11ShaderResourceView *n[4]={};ctx->PSSetShaderResources(0,4,n);ctx->OMSetRenderTargets(0,nullptr,nullptr);}
    void draw(ID3D11RenderTargetView *target,ID3D11PixelShader *shader,UINT w,UINT h){
        D3D11_VIEWPORT vp{0,0,float(w),float(h),0,1};ctx->RSSetViewports(1,&vp);ctx->OMSetRenderTargets(1,&target,nullptr);
        ctx->UpdateSubresource(constants.Get(),0,nullptr,&cfg,0,0);ID3D11Buffer *cb=constants.Get();ctx->PSSetConstantBuffers(0,1,&cb);
        ID3D11ShaderResourceView *views[]={yview.Get(),uvview.Get(),curveview.Get(),master_view.Get()};if(shader==gradeps.Get())views[3]=nullptr;
        ctx->PSSetShaderResources(0,4,views);ID3D11SamplerState *s=sampler.Get();ctx->PSSetSamplers(0,1,&s);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);ctx->VSSetShader(vs.Get(),nullptr,0);ctx->PSSetShader(shader,nullptr,0);ctx->Draw(3,0);unbind();
    }
    void upload(){
        if(!frame||!frame->data[0])throw std::runtime_error("No decoded frame");if(!dirty)return;
        auto *t=reinterpret_cast<ID3D11Texture2D*>(frame->data[0]);D3D11_TEXTURE2D_DESC d{};t->GetDesc(&d);
        if(d.Format!=DXGI_FORMAT_P010&&d.Format!=DXGI_FORMAT_NV12)throw std::runtime_error("Only NV12/P010 hardware frames are supported");
        if(!source_tex){d.ArraySize=1;d.MipLevels=1;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;d.MiscFlags=0;d.CPUAccessFlags=0;d.Usage=D3D11_USAGE_DEFAULT;
          dxcheck(dev->CreateTexture2D(&d,nullptr,&source_tex),"Source texture");D3D11_SHADER_RESOURCE_VIEW_DESC v{};v.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D;v.Texture2D.MipLevels=1;
          v.Format=d.Format==DXGI_FORMAT_P010?DXGI_FORMAT_R16_UNORM:DXGI_FORMAT_R8_UNORM;dxcheck(dev->CreateShaderResourceView(source_tex.Get(),&v,&yview),"Y view");
          v.Format=d.Format==DXGI_FORMAT_P010?DXGI_FORMAT_R16G16_UNORM:DXGI_FORMAT_R8G8_UNORM;dxcheck(dev->CreateShaderResourceView(source_tex.Get(),&v,&uvview),"UV view");}
        ctx->CopySubresourceRegion(source_tex.Get(),0,0,0,0,t,(UINT)(uintptr_t)frame->data[1],nullptr);
        cfg.tenbit=d.Format==DXGI_FORMAT_P010;cfg.uvscale[0]=float(frame->width)/d.Width;cfg.uvscale[1]=float(frame->height)/d.Height;cfg.texel[0]=1.0f/frame->width;cfg.texel[1]=1.0f/frame->height;dirty=false;
    }
    void master(int divisor){
        if(!configured)throw std::runtime_error("Configure source profile first");if(cfg.profile==4&&!dlog_ready)throw std::runtime_error("Verified Action 6 approximation missing");
        upload();UINT w=(std::max)(1,frame->width/divisor),h=(std::max)(1,frame->height/divisor);
        if(w!=mw||h!=mh){master_valid=false;unbind();master_view.Reset();master_rtv.Reset();master_tex.Reset();mw=w;mh=h;D3D11_TEXTURE2D_DESC d{};d.Width=w;d.Height=h;d.ArraySize=d.MipLevels=1;d.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;d.SampleDesc.Count=1;d.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
          dxcheck(dev->CreateTexture2D(&d,nullptr,&master_tex),"FP16 master texture");dxcheck(dev->CreateRenderTargetView(master_tex.Get(),nullptr,&master_rtv),"Master target");dxcheck(dev->CreateShaderResourceView(master_tex.Get(),nullptr,&master_view),"Master view");}
        if(master_valid)return;
        if(film.enabled()&&!cfg.bypass){
            if(cfg.profile!=4)throw std::runtime_error("Film presets require Action 6 D-Log M");
            ctx->UpdateSubresource(constants.Get(),0,nullptr,&cfg,0,0);ID3D11Buffer *cb=constants.Get();ctx->PSSetConstantBuffers(0,1,&cb);
            ID3D11ShaderResourceView *views[]={yview.Get(),uvview.Get(),curveview.Get(),nullptr};ctx->PSSetShaderResources(0,4,views);
            ID3D11SamplerState *s=sampler.Get();ctx->PSSetSamplers(0,1,&s);ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);ctx->VSSetShader(vs.Get(),nullptr,0);
            film.render(master_rtv.Get(),mw,mh,UINT(llround(position()*av_q2d(rate))));unbind();
        }else draw(master_rtv.Get(),gradeps.Get(),mw,mh);
        master_valid=true;
    }
    void packets(){AVPacket *p=av_packet_alloc();if(!p)throw std::bad_alloc();for(;;){int ret=avcodec_receive_packet(enc,p);if(ret==AVERROR(EAGAIN)||ret==AVERROR_EOF)break;if(ret<0){av_packet_free(&p);avcheck(ret,"Receive NVENC packet");}if(p->duration<=0)p->duration=1;av_packet_rescale_ts(p,enc->time_base,outstream->time_base);p->stream_index=outstream->index;ret=av_interleaved_write_frame(output,p);av_packet_unref(p);if(ret<0){av_packet_free(&p);avcheck(ret,"Write video packet");}}av_packet_free(&p);}
public:
    explicit Decoder(const std::string &path){try{
        ComPtr<IDXGIFactory1> f;dxcheck(CreateDXGIFactory1(IID_PPV_ARGS(&f)),"DXGI factory");ComPtr<IDXGIAdapter1>a;for(UINT i=0;f->EnumAdapters1(i,&a)!=DXGI_ERROR_NOT_FOUND;++i){DXGI_ADAPTER_DESC1 d{};a->GetDesc1(&d);if(d.VendorId==0x10de&&!(d.Flags&DXGI_ADAPTER_FLAG_SOFTWARE))break;a.Reset();}if(!a)throw std::runtime_error("NVIDIA GPU not found");D3D_FEATURE_LEVEL level;
        dxcheck(D3D11CreateDevice(a.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,D3D11_CREATE_DEVICE_VIDEO_SUPPORT|D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,&dev,&level,&ctx),"NVIDIA D3D11 device");
        hw=av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_D3D11VA);if(!hw)throw std::bad_alloc();auto *d=reinterpret_cast<AVD3D11VADeviceContext*>(reinterpret_cast<AVHWDeviceContext*>(hw->data)->hwctx);d->device=dev.Get();d->device->AddRef();avcheck(av_hwdevice_ctx_init(hw),"Hardware context");
        avcheck(avformat_open_input(&input,path.c_str(),nullptr,nullptr),"Open input");avcheck(avformat_find_stream_info(input,nullptr),"Stream info");const AVCodec *codec=nullptr;stream=av_find_best_stream(input,AVMEDIA_TYPE_VIDEO,-1,-1,&codec,0);avcheck(stream,"Video stream");dec=avcodec_alloc_context3(codec);if(!dec)throw std::bad_alloc();avcheck(avcodec_parameters_to_context(dec,input->streams[stream]->codecpar),"Codec parameters");dec->get_format=choose;dec->hw_device_ctx=av_buffer_ref(hw);avcheck(avcodec_open2(dec,codec,nullptr),"Hardware decoder");packet=av_packet_alloc();frame=av_frame_alloc();if(!packet||!frame)throw std::bad_alloc();rate=av_guess_frame_rate(input,input->streams[stream],nullptr);if(rate.num<=0||rate.den<=0)throw std::runtime_error("Unknown source frame rate");
    }catch(...){cleanup();throw;}}
    ~Decoder(){cleanup();}
    bool next(){
      AVFrame *candidate=av_frame_alloc();if(!candidate)throw std::bad_alloc();
      try{for(;;){
        int e=avcodec_receive_frame(dec,candidate);
        if(e==0){if(candidate->format!=AV_PIX_FMT_D3D11)throw std::runtime_error("Non-GPU decoder frame");av_frame_unref(frame);av_frame_move_ref(frame,candidate);av_frame_free(&candidate);++decoded;dirty=true;master_valid=false;return true;}
        if(e==AVERROR_EOF){av_frame_free(&candidate);return false;}
        if(e!=AVERROR(EAGAIN))avcheck(e,"Decode");
        if(eof){av_frame_free(&candidate);return false;}
        for(;;){e=av_read_frame(input,packet);if(e==AVERROR_EOF){eof=true;avcheck(avcodec_send_packet(dec,nullptr),"Flush decoder");break;}avcheck(e,"Read packet");if(packet->stream_index==stream){e=avcodec_send_packet(dec,packet);av_packet_unref(packet);avcheck(e,"Send packet");break;}av_packet_unref(packet);}
      }}catch(...){av_frame_free(&candidate);throw;}
    }
    void configure(int profile,const std::string &shader){
        if(profile<1||profile>4)throw std::runtime_error("Confirm source profile");cfg.profile=profile;master_valid=false;
        auto compile=[&](const char *entry,const char *target){ComPtr<ID3DBlob> blob,error;HRESULT h=D3DCompile(shader.data(),shader.size(),nullptr,nullptr,nullptr,entry,target,D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&blob,&error);if(FAILED(h)&&error)throw std::runtime_error(std::string((char*)error->GetBufferPointer(),error->GetBufferSize()));dxcheck(h,entry);return blob;};
        auto vb=compile("vertex","vs_4_0");dxcheck(dev->CreateVertexShader(vb->GetBufferPointer(),vb->GetBufferSize(),nullptr,&vs),"Vertex shader");const char *names[]={"gradePixel","previewPixel","exportY","exportUV"};ID3D11PixelShader **dest[]={gradeps.ReleaseAndGetAddressOf(),previewps.ReleaseAndGetAddressOf(),yps.ReleaseAndGetAddressOf(),uvps.ReleaseAndGetAddressOf()};for(int i=0;i<4;++i){auto b=compile(names[i],"ps_4_0");dxcheck(dev->CreatePixelShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,dest[i]),names[i]);}
        D3D11_SAMPLER_DESC sd{};sd.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;sd.AddressU=sd.AddressV=sd.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP;dxcheck(dev->CreateSamplerState(&sd,&sampler),"Sampler");D3D11_BUFFER_DESC bd{};bd.ByteWidth=sizeof(Config);bd.BindFlags=D3D11_BIND_CONSTANT_BUFFER;bd.Usage=D3D11_USAGE_DEFAULT;dxcheck(dev->CreateBuffer(&bd,nullptr,&constants),"Constants");film.configure(dev.Get(),ctx.Get(),shader);configured=true;
    }
    void set_grade(const std::vector<float>&v){if(v.size()!=12)throw std::runtime_error("Expected 12 grading values");for(float x:v)if(!std::isfinite(x))throw std::runtime_error("Non-finite grade");if(memcmp(cfg.grade,v.data(),48))master_valid=false;memcpy(cfg.grade,v.data(),48);}
    void set_film(const py::dict &payload){if(!configured)throw std::runtime_error("Configure engine before film settings");if(!payload.empty()&&cfg.profile!=4)throw std::runtime_error("Film presets require Action 6 D-Log M");film.set(payload);master_valid=false;}
    void set_dlog(const std::vector<float>&curve,const std::vector<float>&matrix){if(curve.size()!=4097||matrix.size()!=9)throw std::runtime_error("Invalid camera transform");for(int r=0;r<3;++r)for(int c=0;c<3;++c)cfg.matrix[r*4+c]=matrix[r*3+c];D3D11_TEXTURE1D_DESC d{};d.Width=4097;d.MipLevels=d.ArraySize=1;d.Format=DXGI_FORMAT_R32_FLOAT;d.Usage=D3D11_USAGE_IMMUTABLE;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;D3D11_SUBRESOURCE_DATA data{curve.data(),0,0};curveview.Reset();curve_tex.Reset();dxcheck(dev->CreateTexture1D(&d,&data,&curve_tex),"Camera curve");dxcheck(dev->CreateShaderResourceView(curve_tex.Get(),nullptr,&curveview),"Camera curve view");dlog_ready=true;master_valid=false;}
    void attach(std::uintptr_t handle){hwnd=(HWND)handle;if(!IsWindow(hwnd))throw std::runtime_error("Invalid preview window");ComPtr<IDXGIDevice>d;dxcheck(dev.As(&d),"DXGI device");ComPtr<IDXGIAdapter>a;d->GetAdapter(&a);ComPtr<IDXGIFactory2>f;dxcheck(a->GetParent(IID_PPV_ARGS(&f)),"Factory");RECT r{};GetClientRect(hwnd,&r);ow=(std::max)(1L,r.right);oh=(std::max)(1L,r.bottom);DXGI_SWAP_CHAIN_DESC1 sd{};sd.Width=ow;sd.Height=oh;sd.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;sd.SampleDesc.Count=1;sd.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;sd.BufferCount=2;sd.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;sd.Scaling=DXGI_SCALING_STRETCH;dxcheck(f->CreateSwapChainForHwnd(dev.Get(),hwnd,&sd,nullptr,nullptr,&chain),"HDR swapchain");ComPtr<IDXGISwapChain3>c;dxcheck(chain.As(&c),"Swapchain3");UINT support;dxcheck(c->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,&support),"scRGB support");if(!(support&DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))throw std::runtime_error("scRGB unavailable");dxcheck(c->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709),"scRGB");back_target();}
    void render_preview(bool swap){if(!chain)throw std::runtime_error("No preview attached");master(scale);RECT r{};GetClientRect(hwnd,&r);UINT w=(std::max)(1L,r.right),h=(std::max)(1L,r.bottom);if(w!=ow||h!=oh){unbind();backview.Reset();dxcheck(chain->ResizeBuffers(0,w,h,DXGI_FORMAT_UNKNOWN,0),"Resize");ow=w;oh=h;back_target();}hdr=false;ComPtr<IDXGIOutput>out;if(SUCCEEDED(chain->GetContainingOutput(&out))){ComPtr<IDXGIOutput6>o;if(SUCCEEDED(out.As(&o))){DXGI_OUTPUT_DESC1 desc{};if(SUCCEEDED(o->GetDesc1(&desc)))hdr=desc.ColorSpace==DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;}}cfg.hdr=hdr;
        double fit=(std::min)(double(ow)/frame->width,double(oh)/frame->height);if(native_pixels)view_zoom=1/fit;
        double image_w=frame->width*fit*view_zoom,image_h=frame->height*fit*view_zoom;
        double margin_x=(std::min)(.5,double(ow)/(2*image_w)),margin_y=(std::min)(.5,double(oh)/(2*image_h));
        view_x=std::clamp(view_x,margin_x,1-margin_x);view_y=std::clamp(view_y,margin_y,1-margin_y);
        double left=ow*.5-view_x*image_w,top=oh*.5-view_y*image_h;
        if(native_pixels){left=std::round(left);top=std::round(top);view_x=(ow*.5-left)/image_w;view_y=(oh*.5-top)/image_h;}
        double x0=(std::max)(0.,left),y0=(std::max)(0.,top),x1=(std::min)(double(ow),left+image_w),y1=(std::min)(double(oh),top+image_h);
        cfg.preview[0]=float((x0-left)/image_w);cfg.preview[1]=float((y0-top)/image_h);cfg.preview[2]=float((x1-x0)/image_w);cfg.preview[3]=float((y1-y0)/image_h);
        float wv=float(x1-x0),hv=float(y1-y0);const float black[4]={0,0,0,1};ctx->ClearRenderTargetView(backview.Get(),black);D3D11_VIEWPORT vp{float(x0),float(y0),wv,hv,0,1};ctx->RSSetViewports(1,&vp);ID3D11RenderTargetView*t=backview.Get();ctx->OMSetRenderTargets(1,&t,nullptr);ctx->UpdateSubresource(constants.Get(),0,nullptr,&cfg,0,0);ID3D11Buffer*b=constants.Get();ctx->PSSetConstantBuffers(0,1,&b);ID3D11ShaderResourceView*v=master_view.Get();ctx->PSSetShaderResources(3,1,&v);ID3D11SamplerState*s=sampler.Get();ctx->PSSetSamplers(0,1,&s);ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);ctx->VSSetShader(vs.Get(),nullptr,0);ctx->PSSetShader(previewps.Get(),nullptr,0);ctx->Draw(3,0);unbind();if(swap)dxcheck(chain->Present(0,0),"Present");}
    void present(){render_preview(true);}
    void set_view(double zoom,double x,double y,bool pixels=false){
        if(!std::isfinite(zoom)||!std::isfinite(x)||!std::isfinite(y)||zoom<.05||zoom>64||x<0||x>1||y<0||y>1)throw std::runtime_error("Invalid preview view");
        view_zoom=zoom;view_x=x;view_y=y;native_pixels=pixels;
    }
    std::vector<double> view()const{return {view_zoom,view_x,view_y};}
    std::vector<float> preview_region()const{return {cfg.preview[0],cfg.preview[1],cfg.preview[2],cfg.preview[3]};}
    std::vector<UINT> preview_size()const{return {ow,oh};}
    py::bytes read_preview(){
        render_preview(false);ComPtr<ID3D11Resource>resource;backview->GetResource(&resource);ComPtr<ID3D11Texture2D>source;dxcheck(resource.As(&source),"Preview validation texture");
        D3D11_TEXTURE2D_DESC desc{};source->GetDesc(&desc);desc.Usage=D3D11_USAGE_STAGING;desc.BindFlags=0;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;desc.MiscFlags=0;
        ComPtr<ID3D11Texture2D>staging;dxcheck(dev->CreateTexture2D(&desc,nullptr,&staging),"Preview validation staging");ctx->CopyResource(staging.Get(),source.Get());
        D3D11_MAPPED_SUBRESOURCE map;dxcheck(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"Preview validation map");std::string bytes;bytes.resize(size_t(ow)*oh*8);
        for(UINT y=0;y<oh;y++)memcpy(bytes.data()+size_t(y)*ow*8,(char*)map.pData+y*map.RowPitch,ow*8);ctx->Unmap(staging.Get(),0);++readbacks;return py::bytes(bytes);
    }
    void set_scale(int s){if(s!=1&&s!=2&&s!=4)throw std::runtime_error("Preview divisor must be 1, 2 or 4");scale=s;}
    void set_bypass(bool v){if(cfg.bypass!=int(v))master_valid=false;cfg.bypass=v;}
    bool seek(double seconds){if(!std::isfinite(seconds)||seconds<0)throw std::runtime_error("Invalid seek");auto st=input->streams[stream];int64_t base=st->start_time==AV_NOPTS_VALUE?0:st->start_time;int64_t target=base+(int64_t)llround(seconds/av_q2d(st->time_base));avcheck(av_seek_frame(input,stream,target,AVSEEK_FLAG_BACKWARD),"Seek");avcodec_flush_buffers(dec);eof=false;while(next())if(frame->best_effort_timestamp>=target)return true;return false;}
    double position()const{if(!frame||frame->best_effort_timestamp==AV_NOPTS_VALUE)return 0;auto st=input->streams[stream];int64_t start=st->start_time==AV_NOPTS_VALUE?0:st->start_time;return(frame->best_effort_timestamp-start)*av_q2d(st->time_base);}
    void start_export(const std::string &path,int mbps,int quality){if(output)throw std::runtime_error("Export already running");if(mbps<1||mbps>2000||quality< -1||quality>51)throw std::runtime_error("Invalid bitrate or quality");try{
        avcheck(avformat_alloc_output_context2(&output,nullptr,"mp4",path.c_str()),"MP4 output");const AVCodec *codec=avcodec_find_encoder_by_name("hevc_nvenc");if(!codec)throw std::runtime_error("NVENC unavailable");enc=avcodec_alloc_context3(codec);if(!enc)throw std::bad_alloc();enc->width=dec->width;enc->height=dec->height;enc->pix_fmt=AV_PIX_FMT_D3D11;enc->sw_pix_fmt=AV_PIX_FMT_P010;enc->time_base=av_inv_q(rate);enc->framerate=rate;enc->sample_aspect_ratio=dec->sample_aspect_ratio;enc->color_primaries=AVCOL_PRI_BT2020;enc->color_trc=AVCOL_TRC_ARIB_STD_B67;enc->colorspace=AVCOL_SPC_BT2020_NCL;enc->color_range=AVCOL_RANGE_MPEG;enc->chroma_sample_location=AVCHROMA_LOC_CENTER;enc->bit_rate=quality<0?(int64_t)mbps*1000000:0;enc->gop_size=(int)llround(2*av_q2d(rate));enc->max_b_frames=2;if(output->oformat->flags&AVFMT_GLOBALHEADER)enc->flags|=AV_CODEC_FLAG_GLOBAL_HEADER;
        encode_frames=av_hwframe_ctx_alloc(hw);if(!encode_frames)throw std::bad_alloc();auto *fc=(AVHWFramesContext*)encode_frames->data;fc->format=AV_PIX_FMT_D3D11;fc->sw_format=AV_PIX_FMT_P010;fc->width=enc->width;fc->height=enc->height;fc->initial_pool_size=0;((AVD3D11VAFramesContext*)fc->hwctx)->BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;avcheck(av_hwframe_ctx_init(encode_frames),"NVENC P010 pool");enc->hw_frames_ctx=av_buffer_ref(encode_frames);AVDictionary *opts=nullptr;av_dict_set(&opts,"preset","p5",0);av_dict_set(&opts,"profile","main10",0);av_dict_set(&opts,"rc","vbr",0);if(quality>=0)av_dict_set_int(&opts,"cq",quality,0);int ret=avcodec_open2(enc,codec,&opts);av_dict_free(&opts);avcheck(ret,"Open NVENC Main10");outstream=avformat_new_stream(output,nullptr);if(!outstream)throw std::bad_alloc();outstream->time_base=enc->time_base;avcheck(avcodec_parameters_from_context(outstream->codecpar,enc),"Output codec parameters");outstream->codecpar->codec_tag=MKTAG('h','v','c','1');avcheck(avio_open(&output->pb,path.c_str(),AVIO_FLAG_WRITE),"Open temporary video");avcheck(avformat_write_header(output,nullptr),"MP4 header");exported=0;
    }catch(...){cleanup_export();throw;}}
    void encode_current(){if(!enc)throw std::runtime_error("Export not started");master(1);AVFrame *out=av_frame_alloc();if(!out)throw std::bad_alloc();try{
        avcheck(av_hwframe_get_buffer(encode_frames,out,0),"NVENC frame");auto *t=(ID3D11Texture2D*)out->data[0];D3D11_RENDER_TARGET_VIEW_DESC d{};d.ViewDimension=D3D11_RTV_DIMENSION_TEXTURE2D;d.Format=DXGI_FORMAT_R16_UNORM;ComPtr<ID3D11RenderTargetView>y,u;dxcheck(dev->CreateRenderTargetView(t,&d,&y),"Export luma target");d.Format=DXGI_FORMAT_R16G16_UNORM;dxcheck(dev->CreateRenderTargetView(t,&d,&u),"Export chroma target");draw(y.Get(),yps.Get(),enc->width,enc->height);draw(u.Get(),uvps.Get(),enc->width/2,enc->height/2);ctx->Flush();out->pts=exported;out->color_primaries=enc->color_primaries;out->color_trc=enc->color_trc;out->colorspace=enc->colorspace;out->color_range=enc->color_range;avcheck(avcodec_send_frame(enc,out),"Encode Main10 frame");++exported;av_frame_free(&out);packets();
    }catch(...){av_frame_free(&out);throw;}}
    void finish_export(){if(!enc)throw std::runtime_error("Export not started");try{avcheck(avcodec_send_frame(enc,nullptr),"Flush NVENC");packets();avcheck(av_write_trailer(output),"Finish MP4");cleanup_export();}catch(...){cleanup_export();throw;}}
    py::bytes read_master(){master(1);D3D11_TEXTURE2D_DESC d{};master_tex->GetDesc(&d);d.Usage=D3D11_USAGE_STAGING;d.BindFlags=0;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;ComPtr<ID3D11Texture2D>t;dxcheck(dev->CreateTexture2D(&d,nullptr,&t),"Validation staging texture");ctx->CopyResource(t.Get(),master_tex.Get());D3D11_MAPPED_SUBRESOURCE map;dxcheck(ctx->Map(t.Get(),0,D3D11_MAP_READ,0,&map),"Read validation master");std::string bytes;bytes.resize(mw*mh*8);for(UINT y=0;y<mh;++y)memcpy(bytes.data()+y*mw*8,(char*)map.pData+y*map.RowPitch,mw*8);ctx->Unmap(t.Get(),0);++readbacks;return py::bytes(bytes);}
    py::bytes read_film_test(py::bytes rgba,UINT w,UINT h,UINT index){
        if(!configured||!film.enabled()||!w||!h||w>8192||h>8192)throw std::runtime_error("Configure a film before validation");
        std::string pixels=rgba;if(pixels.size()!=size_t(w)*h*16)throw std::runtime_error("Expected FP32 RGBA test pixels");
        D3D11_TEXTURE2D_DESC td{};td.Width=w;td.Height=h;td.MipLevels=td.ArraySize=1;td.SampleDesc.Count=1;td.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;td.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init{pixels.data(),w*16,0};ComPtr<ID3D11Texture2D>in,out,staging;ComPtr<ID3D11ShaderResourceView>view;ComPtr<ID3D11RenderTargetView>target;
        dxcheck(dev->CreateTexture2D(&td,&init,&in),"Validation input");dxcheck(dev->CreateShaderResourceView(in.Get(),nullptr,&view),"Validation input view");
        td.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;td.BindFlags=D3D11_BIND_RENDER_TARGET;dxcheck(dev->CreateTexture2D(&td,nullptr,&out),"Validation output");dxcheck(dev->CreateRenderTargetView(out.Get(),nullptr,&target),"Validation output view");
        Config saved=cfg;cfg.texel[0]=1.0f/w;cfg.texel[1]=1.0f/h;ctx->UpdateSubresource(constants.Get(),0,nullptr,&cfg,0,0);ID3D11Buffer* cb=constants.Get();ctx->PSSetConstantBuffers(0,1,&cb);
        ID3D11SamplerState* smp=sampler.Get();ctx->PSSetSamplers(0,1,&smp);ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);ctx->VSSetShader(vs.Get(),nullptr,0);
        try{film.render(target.Get(),w,h,index,view.Get());}catch(...){cfg=saved;throw;}cfg=saved;master_valid=false;
        td.BindFlags=0;td.Usage=D3D11_USAGE_STAGING;td.CPUAccessFlags=D3D11_CPU_ACCESS_READ;dxcheck(dev->CreateTexture2D(&td,nullptr,&staging),"Validation readback");ctx->CopyResource(staging.Get(),out.Get());
        D3D11_MAPPED_SUBRESOURCE map;dxcheck(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map),"Validation map");std::string result;result.resize(size_t(w)*h*8);
        for(UINT y=0;y<h;y++)memcpy(result.data()+size_t(y)*w*8,(char*)map.pData+y*map.RowPitch,w*8);ctx->Unmap(staging.Get(),0);++readbacks;return py::bytes(result);
    }
    long long count()const{return decoded;}long long export_count()const{return exported;}long long cpu_readbacks()const{return readbacks;}bool hdr_active()const{return hdr;}
};
PYBIND11_MODULE(hdr_engine_film,m){py::class_<Decoder>(m,"Decoder").def(py::init<const std::string&>()).def("next",&Decoder::next).def("configure",&Decoder::configure).def("set_dlog",&Decoder::set_dlog).def("set_film",&Decoder::set_film).def("set_grade",&Decoder::set_grade).def("attach",&Decoder::attach).def("present",&Decoder::present).def("seek",&Decoder::seek).def("set_view",&Decoder::set_view,py::arg("zoom"),py::arg("x"),py::arg("y"),py::arg("native_pixels")=false).def_property_readonly("view",&Decoder::view).def_property_readonly("preview_region",&Decoder::preview_region).def_property_readonly("preview_size",&Decoder::preview_size).def("read_preview",&Decoder::read_preview).def("set_scale",&Decoder::set_scale).def("set_bypass",&Decoder::set_bypass).def("start_export",&Decoder::start_export).def("encode_current",&Decoder::encode_current).def("finish_export",&Decoder::finish_export).def("read_film_test",&Decoder::read_film_test).def("read_master",&Decoder::read_master).def_property_readonly("position",&Decoder::position).def_property_readonly("count",&Decoder::count).def_property_readonly("export_count",&Decoder::export_count).def_property_readonly("cpu_readbacks",&Decoder::cpu_readbacks).def_property_readonly("hdr_active",&Decoder::hdr_active);}
