// Experimental D3D11 hardware decoder. No uncompressed frames cross into Python.
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <pybind11/pybind11.h>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_d3d11va.h>
#include <libavutil/error.h>
}
using Microsoft::WRL::ComPtr;
namespace py = pybind11;

static void avcheck(int err, const char *where) {
    if (err < 0) { char text[AV_ERROR_MAX_STRING_SIZE]{}; av_strerror(err,text,sizeof(text)); throw std::runtime_error(std::string(where)+": "+text); }
}
static AVPixelFormat choose_format(AVCodecContext *, const AVPixelFormat *p) {
    for (; *p != AV_PIX_FMT_NONE; ++p) if (*p == AV_PIX_FMT_D3D11) return *p;
    return AV_PIX_FMT_NONE;
}

class Decoder {
    ComPtr<ID3D11Device> device_;
    AVBufferRef *hw_ = nullptr;
    AVFormatContext *format_ = nullptr;
    AVCodecContext *codec_ = nullptr;
    AVPacket *packet_ = nullptr;
    AVFrame *frame_ = nullptr;
    int stream_ = -1;
    bool eof_ = false;
    long long count_ = 0;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<IDXGISwapChain1> chain_;
    ComPtr<ID3D11RenderTargetView> target_;
    ComPtr<ID3D11VertexShader> vertex_;
    ComPtr<ID3D11PixelShader> pixel_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Texture2D> texture_;
    ComPtr<ID3D11ShaderResourceView> yview_, uvview_;
    ComPtr<ID3D11Buffer> constants_;
    HWND hwnd_ = nullptr;
    UINT output_width_ = 0, output_height_ = 0;
    int input_profile_ = 0;
    bool hdr_ = false;
    static void dxcheck(HRESULT hr, const char *where) {
        if (FAILED(hr)) throw std::runtime_error(std::string(where)+" (HRESULT "+std::to_string((unsigned long)hr)+")");
    }
    void update_target() {
        ComPtr<ID3D11Texture2D> buffer;
        dxcheck(chain_->GetBuffer(0,IID_PPV_ARGS(&buffer)),"Get swapchain buffer");
        dxcheck(device_->CreateRenderTargetView(buffer.Get(),nullptr,&target_),"Create render target");
    }
    void close() {
        av_frame_free(&frame_); av_packet_free(&packet_); avcodec_free_context(&codec_);
        avformat_close_input(&format_); av_buffer_unref(&hw_);
    }
public:
    explicit Decoder(const std::string &path) {
      try {
        ComPtr<IDXGIFactory1> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) throw std::runtime_error("DXGI factory unavailable");
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i=0; factory->EnumAdapters1(i,&adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{}; adapter->GetDesc1(&desc);
            if (desc.VendorId==0x10de && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
            adapter.Reset();
        }
        if (!adapter) throw std::runtime_error("NVIDIA GPU not found");
        D3D_FEATURE_LEVEL level;
        if (FAILED(D3D11CreateDevice(adapter.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,D3D11_CREATE_DEVICE_VIDEO_SUPPORT|D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,&device_,&level,&context_)))
            throw std::runtime_error("Failed to create NVIDIA D3D11 video device");
        hw_=av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_D3D11VA);
        if (!hw_) throw std::runtime_error("Cannot allocate D3D11 hardware context");
        auto *base=reinterpret_cast<AVHWDeviceContext*>(hw_->data);
        auto *d3d=reinterpret_cast<AVD3D11VADeviceContext*>(base->hwctx);
        d3d->device=device_.Get(); d3d->device->AddRef();
        avcheck(av_hwdevice_ctx_init(hw_),"Initialize FFmpeg D3D11 device");
        avcheck(avformat_open_input(&format_,path.c_str(),nullptr,nullptr),"Open input");
        avcheck(avformat_find_stream_info(format_,nullptr),"Read streams");
        const AVCodec *decoder=nullptr;
        stream_=av_find_best_stream(format_,AVMEDIA_TYPE_VIDEO,-1,-1,&decoder,0);
        avcheck(stream_,"Find video stream");
        codec_=avcodec_alloc_context3(decoder); if (!codec_) throw std::runtime_error("Cannot allocate codec context");
        avcheck(avcodec_parameters_to_context(codec_,format_->streams[stream_]->codecpar),"Read codec parameters");
        codec_->get_format=choose_format; codec_->hw_device_ctx=av_buffer_ref(hw_);
        avcheck(avcodec_open2(codec_,decoder,nullptr),"Open hardware decoder");
        packet_=av_packet_alloc(); frame_=av_frame_alloc();
        if (!packet_ || !frame_) throw std::runtime_error("Cannot allocate frame buffers");
      } catch (...) { close(); throw; }
    }
    ~Decoder() { close(); }
    bool next() {
        av_frame_unref(frame_);
        for (;;) {
            int ret=avcodec_receive_frame(codec_,frame_);
            if (ret==0) {
                if (frame_->format != AV_PIX_FMT_D3D11) throw std::runtime_error("Decoder did not return GPU frames");
                ++count_; return true;
            }
            if (ret==AVERROR_EOF) return false;
            if (ret!=AVERROR(EAGAIN)) avcheck(ret,"Receive frame");
            if (eof_) return false;
            for (;;) {
                ret=av_read_frame(format_,packet_);
                if (ret==AVERROR_EOF) { eof_=true; avcheck(avcodec_send_packet(codec_,nullptr),"Flush decoder"); break; }
                avcheck(ret,"Read packet");
                if (packet_->stream_index==stream_) {
                    ret=avcodec_send_packet(codec_,packet_); av_packet_unref(packet_);
                    avcheck(ret,"Send packet"); break;
                }
                av_packet_unref(packet_);
            }
        }
    }
    void attach(std::uintptr_t handle, int profile) {
        if (profile < 1 || profile > 3) throw std::runtime_error("Only confirmed Rec.709, HLG and PQ sources are supported");
        hwnd_ = reinterpret_cast<HWND>(handle); input_profile_=profile;
        if (!IsWindow(hwnd_)) throw std::runtime_error("Invalid preview window");
        ComPtr<IDXGIDevice> dxgi; dxcheck(device_.As(&dxgi),"Get DXGI device");
        ComPtr<IDXGIAdapter> adapter; dxcheck(dxgi->GetAdapter(&adapter),"Get adapter");
        ComPtr<IDXGIFactory2> factory; dxcheck(adapter->GetParent(IID_PPV_ARGS(&factory)),"Get factory");
        RECT r{}; GetClientRect(hwnd_,&r); output_width_=(std::max)(1L,r.right); output_height_=(std::max)(1L,r.bottom);
        DXGI_SWAP_CHAIN_DESC1 sd{}; sd.Width=output_width_; sd.Height=output_height_; sd.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;
        sd.SampleDesc.Count=1; sd.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.BufferCount=2;
        sd.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD; sd.Scaling=DXGI_SCALING_STRETCH;
        dxcheck(factory->CreateSwapChainForHwnd(device_.Get(),hwnd_,&sd,nullptr,nullptr,&chain_),"Create HDR swapchain");
        ComPtr<IDXGISwapChain3> chain3; dxcheck(chain_.As(&chain3),"Get swapchain3");
        UINT support=0; dxcheck(chain3->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,&support),"Check scRGB support");
        if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) throw std::runtime_error("scRGB presentation is unavailable");
        dxcheck(chain3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709),"Set scRGB output");
        const char *hlsl=R"(
        Texture2D ytex:register(t0); Texture2D uvtex:register(t1); SamplerState samp:register(s0);
        cbuffer Config:register(b0) { int profile; int tenbit; float2 uvscale; };
        struct V { float4 p:SV_Position; float2 uv:TEXCOORD; };
        V vertex(uint id:SV_VertexID) { V o; o.uv=float2((id<<1)&2,id&2); o.p=float4(o.uv*float2(2,-2)+float2(-1,1),0,1); return o; }
        float3 pq(float3 v) { float3 p=pow(max(v,0),1.0/78.84375); return 10000*pow(max(p-0.8359375,0)/max(18.8515625-18.6875*p,0.00001),1.0/0.1593017578); }
        float3 hlg(float3 v) { float3 lo=v*v/3; float3 hi=(exp((v-0.55991073)/0.17883277)+0.28466892)/12; return lerp(lo,hi,step(0.5,v)); }
        float3 rec709(float3 v) { return lerp(v/4.5,pow(max((v+0.099)/1.099,0),1/0.45),step(0.081,v)); }
        float4 pixel(V i):SV_Target { float2 pos=i.uv*uvscale; float y=ytex.Sample(samp,pos).r; float2 uv=uvtex.Sample(samp,pos).rg;
          if(tenbit==1) { y=(y*65535-4096)/56064; uv=(uv*65535-32768)/57344; }
          else { y=(y*255-16)/219; uv=(uv*255-128)/224; }
          float3 c;
          if(profile==1) c=float3(y+1.5748*uv.y,y-0.187324*uv.x-0.468124*uv.y,y+1.8556*uv.x);
          else c=float3(y+1.4746*uv.y,y-0.164553*uv.x-0.571353*uv.y,y+1.8814*uv.x);
          float3 nits;
          if(profile==1) nits=rec709(c)*203;
          else if(profile==2) { float3 scene=hlg(max(c,0)); float l=max(dot(scene,float3(0.2627,0.678,0.0593)),0.00001); nits=1000*scene*pow(l,0.2); }
          else nits=pq(c);
          if(profile!=1) nits=mul(float3x3(1.660491,-0.587641,-0.072850,-0.124550,1.132900,-0.008349,-0.018151,-0.100579,1.118730),nits);
          return float4(nits/80,1); }
        )";
        ComPtr<ID3DBlob> vb,pb,err;
        dxcheck(D3DCompile(hlsl,strlen(hlsl),nullptr,nullptr,nullptr,"vertex","vs_4_0",0,0,&vb,&err),"Compile vertex shader");
        HRESULT hr=D3DCompile(hlsl,strlen(hlsl),nullptr,nullptr,nullptr,"pixel","ps_4_0",0,0,&pb,&err);
        if (FAILED(hr) && err) throw std::runtime_error(std::string((char*)err->GetBufferPointer(),err->GetBufferSize()));
        dxcheck(hr,"Compile video shader");
        dxcheck(device_->CreateVertexShader(vb->GetBufferPointer(),vb->GetBufferSize(),nullptr,&vertex_),"Create vertex shader");
        dxcheck(device_->CreatePixelShader(pb->GetBufferPointer(),pb->GetBufferSize(),nullptr,&pixel_),"Create pixel shader");
        D3D11_SAMPLER_DESC sampler{}; sampler.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR; sampler.AddressU=sampler.AddressV=sampler.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP;
        dxcheck(device_->CreateSamplerState(&sampler,&sampler_),"Create sampler");
        D3D11_BUFFER_DESC bd{}; bd.ByteWidth=16; bd.Usage=D3D11_USAGE_DEFAULT; bd.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        dxcheck(device_->CreateBuffer(&bd,nullptr,&constants_),"Create constants");
        update_target();
    }
    void present() {
        if (!chain_ || !frame_ || !frame_->data[0]) throw std::runtime_error("No decoded frame available");
        auto *source=reinterpret_cast<ID3D11Texture2D*>(frame_->data[0]);
        D3D11_TEXTURE2D_DESC td{}; source->GetDesc(&td);
        if (td.Format!=DXGI_FORMAT_P010 && td.Format!=DXGI_FORMAT_NV12) throw std::runtime_error("Only 8-bit NV12 and 10-bit P010 video supported");
        if (!texture_) {
            td.ArraySize=1; td.MipLevels=1; td.BindFlags=D3D11_BIND_SHADER_RESOURCE; td.MiscFlags=0; td.CPUAccessFlags=0; td.Usage=D3D11_USAGE_DEFAULT;
            dxcheck(device_->CreateTexture2D(&td,nullptr,&texture_),"Create video texture");
            D3D11_SHADER_RESOURCE_VIEW_DESC view{}; view.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D; view.Texture2D.MipLevels=1;
            view.Format=td.Format==DXGI_FORMAT_P010?DXGI_FORMAT_R16_UNORM:DXGI_FORMAT_R8_UNORM;
            dxcheck(device_->CreateShaderResourceView(texture_.Get(),&view,&yview_),"Create luma view");
            view.Format=td.Format==DXGI_FORMAT_P010?DXGI_FORMAT_R16G16_UNORM:DXGI_FORMAT_R8G8_UNORM;
            dxcheck(device_->CreateShaderResourceView(texture_.Get(),&view,&uvview_),"Create chroma view");
        }
        context_->CopySubresourceRegion(texture_.Get(),0,0,0,0,source,(UINT)(uintptr_t)frame_->data[1],nullptr);
        RECT r{}; GetClientRect(hwnd_,&r); UINT w=(std::max)(1L,r.right),h=(std::max)(1L,r.bottom);
        if (w!=output_width_ || h!=output_height_) { context_->OMSetRenderTargets(0,nullptr,nullptr); target_.Reset();
            dxcheck(chain_->ResizeBuffers(0,w,h,DXGI_FORMAT_UNKNOWN,0),"Resize swapchain"); output_width_=w; output_height_=h; update_target(); }
        ComPtr<IDXGIOutput> out; hdr_=false;
        if (SUCCEEDED(chain_->GetContainingOutput(&out))) { ComPtr<IDXGIOutput6> out6; if (SUCCEEDED(out.As(&out6))) { DXGI_OUTPUT_DESC1 desc{}; if (SUCCEEDED(out6->GetDesc1(&desc))) hdr_=desc.ColorSpace==DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020; } }
        float scale=(std::min)(float(w)/frame_->width,float(h)/frame_->height);
        float vw=frame_->width*scale,vh=frame_->height*scale;
        D3D11_VIEWPORT vp{(w-vw)/2,(h-vh)/2,vw,vh,0,1}; context_->RSSetViewports(1,&vp);
        ID3D11RenderTargetView *target=target_.Get(); const float black[]={0,0,0,1}; context_->ClearRenderTargetView(target,black); context_->OMSetRenderTargets(1,&target,nullptr);
        struct {int profile,tenbit; float uvscale[2];} cfg{input_profile_,td.Format==DXGI_FORMAT_P010,{float(frame_->width)/td.Width,float(frame_->height)/td.Height}};
        context_->UpdateSubresource(constants_.Get(),0,nullptr,&cfg,0,0);
        ID3D11Buffer *cb=constants_.Get(); context_->PSSetConstantBuffers(0,1,&cb);
        ID3D11ShaderResourceView *views[]={yview_.Get(),uvview_.Get()}; context_->PSSetShaderResources(0,2,views);
        ID3D11SamplerState *s=sampler_.Get(); context_->PSSetSamplers(0,1,&s);
        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST); context_->VSSetShader(vertex_.Get(),nullptr,0); context_->PSSetShader(pixel_.Get(),nullptr,0); context_->Draw(3,0);
        ID3D11ShaderResourceView *empty[]={nullptr,nullptr}; context_->PSSetShaderResources(0,2,empty);
        dxcheck(chain_->Present(1,0),"Present HDR video");
    }
    bool hdr_active() const { return hdr_; }
    long long count() const { return count_; }
    void test_p010() {
        D3D11_TEXTURE2D_DESC d{}; d.Width=1920;d.Height=1080;d.MipLevels=1;d.ArraySize=1;d.Format=DXGI_FORMAT_P010;d.SampleDesc.Count=1;d.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
        ComPtr<ID3D11Texture2D> t;dxcheck(device_->CreateTexture2D(&d,nullptr,&t),"P010 texture");
        D3D11_RENDER_TARGET_VIEW_DESC rd{};rd.ViewDimension=D3D11_RTV_DIMENSION_TEXTURE2D;rd.Format=DXGI_FORMAT_R16_UNORM;
        ComPtr<ID3D11RenderTargetView> y,u;dxcheck(device_->CreateRenderTargetView(t.Get(),&rd,&y),"P010 Y RTV");rd.Format=DXGI_FORMAT_R16G16_UNORM;dxcheck(device_->CreateRenderTargetView(t.Get(),&rd,&u),"P010 UV RTV");
    }
};
PYBIND11_MODULE(gpu_decode, m) {
    py::class_<Decoder>(m,"Decoder").def(py::init<const std::string&>()).def("next",&Decoder::next).def("attach",&Decoder::attach).def("present",&Decoder::present).def("test_p010",&Decoder::test_p010).def_property_readonly("hdr_active",&Decoder::hdr_active).def_property_readonly("count",&Decoder::count);
}
