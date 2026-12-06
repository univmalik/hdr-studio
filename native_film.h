// Native D3D11 film graph. All image buffers and statistical reductions stay on GPU.
#include <array>
#include <algorithm>
#include <cstdint>
class FilmRenderer {
    struct Target {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11RenderTargetView> rtv;
        ComPtr<ID3D11ShaderResourceView> srv;
        UINT w=0,h=0;
    };
    struct Pass {
        UINT w=0,h=0,frame=0,seed=0;
        int radius=0,axis=0,mode=0,pad=0;
        float weights[1025][4]{};
    } pass;
    ID3D11Device *dev=nullptr;ID3D11DeviceContext *ctx=nullptr;
    ComPtr<ID3D11Buffer> params_buffer,pass_buffer;
    std::array<ComPtr<ID3D11PixelShader>,18> shaders;
    std::array<Target,12> images;
    std::vector<std::array<Target,2>> reductions;
    ComPtr<ID3D11Texture1D> scanner,curve;
    ComPtr<ID3D11ShaderResourceView> scanner_view,curve_view;
    float params[256]{};std::vector<float> spatial;
    UINT seed=0;int stock=0;
    enum Stage {Input,Blur,Softness,HaloSource,Halation,Density,Adjacency,Noise,NoiseMix,Stats,Grain,Render,BloomSource,Finish};
    void ensure(Target &t,UINT w,UINT h) {
        if(t.w==w&&t.h==h&&t.tex)return;
        t=Target{};t.w=w;t.h=h;
        D3D11_TEXTURE2D_DESC d{};d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=1;d.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;d.SampleDesc.Count=1;d.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
        dxcheck(dev->CreateTexture2D(&d,nullptr,&t.tex),"Film FP32 texture");
        dxcheck(dev->CreateRenderTargetView(t.tex.Get(),nullptr,&t.rtv),"Film target");
        dxcheck(dev->CreateShaderResourceView(t.tex.Get(),nullptr,&t.srv),"Film source");
    }
    void unbind() {
        ID3D11ShaderResourceView *nil[7]={};ctx->PSSetShaderResources(4,7,nil);ctx->OMSetRenderTargets(0,nullptr,nullptr);
    }
    void draw(Stage stage,ID3D11RenderTargetView *target,UINT w,UINT h,
              ID3D11ShaderResourceView *a=nullptr,ID3D11ShaderResourceView *b=nullptr,
              ID3D11ShaderResourceView *c=nullptr,ID3D11ShaderResourceView *d=nullptr,
              ID3D11RenderTargetView *second=nullptr) {
        unbind();D3D11_VIEWPORT vp{0,0,float(w),float(h),0,1};ctx->RSSetViewports(1,&vp);
        ID3D11RenderTargetView *out[]={target,second};ctx->OMSetRenderTargets(second?2:1,out,nullptr);
        ctx->UpdateSubresource(pass_buffer.Get(),0,nullptr,&pass,0,0);
        ID3D11Buffer *bufs[]={params_buffer.Get(),pass_buffer.Get()};ctx->PSSetConstantBuffers(1,2,bufs);
        ID3D11ShaderResourceView *views[]={a,b,c,d,scanner_view.Get(),curve_view.Get(),images[6].srv.Get()};
        // Never bind the capture image for reading while writing that image.
        if(target==images[6].rtv.Get())views[6]=nullptr;
        ctx->PSSetShaderResources(4,7,views);ctx->PSSetShader(shaders[stage].Get(),nullptr,0);ctx->Draw(3,0);unbind();
    }
    Target &image(int index,UINT w,UINT h){ensure(images[index],w,h);return images[index];}
    void stage(Stage s,int out,UINT w,UINT h,int a=-1,int b=-1,int c=-1,int d=-1) {
        auto &t=image(out,w,h);
        draw(s,t.rtv.Get(),w,h,a<0?nullptr:images[a].srv.Get(),b<0?nullptr:images[b].srv.Get(),c<0?nullptr:images[c].srv.Get(),d<0?nullptr:images[d].srv.Get());
    }
    void blur(int source,int dest,UINT w,UINT h,std::array<float,3> sigma,bool goldKernel) {
        auto &tmp=image(1,w,h);auto &out=image(dest,w,h);
        std::array<int,3> radii{};
        for(int c=0;c<3;c++)if(sigma[c]>.05f)radii[c]=goldKernel?int(3.0*double(sigma[c])+.5):((int(std::nearbyint(double(sigma[c])*8+1))|1)/2);
        pass.radius=*std::max_element(radii.begin(),radii.end());
        if(pass.radius>512)throw std::runtime_error("Film blur radius exceeds the supported image size");
        memset(pass.weights,0,sizeof(pass.weights));
        for(int c=0;c<3;c++){
            double total=0;for(int k=-radii[c];k<=radii[c];k++)total+=radii[c]?std::exp(-.5*k*k/(double(sigma[c])*sigma[c])):1;
            for(int k=-radii[c];k<=radii[c];k++)pass.weights[k+pass.radius][c]=float((radii[c]?std::exp(-.5*k*k/(double(sigma[c])*sigma[c])):1)/total);
        }
        pass.w=w;pass.h=h;pass.axis=0;draw(Blur,tmp.rtv.Get(),w,h,images[source].srv.Get());
        pass.axis=1;draw(Blur,out.rtv.Get(),w,h,tmp.srv.Get());
    }
    std::array<float,3> mm(int offset,UINT w)const{return {float(spatial[offset]*w/36),float(spatial[offset+1]*w/36),float(spatial[offset+2]*w/36)};}
    std::array<float,3> same(float s)const{return {s,s,s};}
public:
    void configure(ID3D11Device *device,ID3D11DeviceContext *context,const std::string &source) {
        dev=device;ctx=context;
        const char *names[]={"filmInput","filmBlur","filmSoftness","filmHaloSource","filmHalation","filmDensity","filmAdjacency","filmNoise","filmNoiseMix","filmStats","filmGrain","filmRender","filmBloomSource","filmFinish"};
        for(int i=0;i<14;i++){
            ComPtr<ID3DBlob>b,e;HRESULT hr=D3DCompile(source.data(),source.size(),nullptr,nullptr,nullptr,names[i],"ps_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&b,&e);
            if(FAILED(hr)&&e)throw std::runtime_error(std::string((char*)e->GetBufferPointer(),e->GetBufferSize()));dxcheck(hr,names[i]);
            dxcheck(dev->CreatePixelShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,&shaders[i]),names[i]);
        }
        D3D11_BUFFER_DESC d{};d.ByteWidth=sizeof(params);d.Usage=D3D11_USAGE_DEFAULT;d.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        params_buffer.Reset();pass_buffer.Reset();dxcheck(dev->CreateBuffer(&d,nullptr,&params_buffer),"Film parameters");
        d.ByteWidth=sizeof(Pass);dxcheck(dev->CreateBuffer(&d,nullptr,&pass_buffer),"Film pass parameters");
    }
    bool enabled()const{return stock!=0;}
    void set(const py::dict &payload) {
        if(payload.empty()){stock=0;for(auto &t:images)t=Target{};reductions.clear();return;}
        auto p=payload["params"].cast<std::vector<float>>();auto s=payload["spatial"].cast<std::vector<float>>();
        auto table=payload["scanner"].cast<std::vector<float>>();auto values=payload["curve"].cast<std::vector<float>>();
        if(p.size()!=256||s.size()!=13||values.size()!=4097||(p[0]!=1&&p[0]!=2)||table.size()!=(p[0]==1?65536:4))throw std::runtime_error("Invalid film model upload");
        for(auto *v:{&p,&s,&table,&values})for(float x:*v)if(!std::isfinite(x))throw std::runtime_error("Non-finite film parameter");
        D3D11_TEXTURE1D_DESC td{};td.Width=UINT(table.size()/4);td.MipLevels=td.ArraySize=1;td.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;td.Usage=D3D11_USAGE_IMMUTABLE;td.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        ComPtr<ID3D11Texture1D>newScan,newCurve;ComPtr<ID3D11ShaderResourceView>newScanView,newCurveView;
        D3D11_SUBRESOURCE_DATA data{table.data(),0,0};dxcheck(dev->CreateTexture1D(&td,&data,&newScan),"Film scanner calibration");dxcheck(dev->CreateShaderResourceView(newScan.Get(),nullptr,&newScanView),"Film scanner view");
        td.Width=4097;td.Format=DXGI_FORMAT_R32_FLOAT;data.pSysMem=values.data();dxcheck(dev->CreateTexture1D(&td,&data,&newCurve),"Film camera response");dxcheck(dev->CreateShaderResourceView(newCurve.Get(),nullptr,&newCurveView),"Film camera view");
        memcpy(params,p.data(),sizeof(params));spatial=s;seed=payload["seed"].cast<UINT>();stock=int(p[0]);scanner=newScan;curve=newCurve;scanner_view=newScanView;curve_view=newCurveView;
        ctx->UpdateSubresource(params_buffer.Get(),0,nullptr,params,0,0);
    }
    void render(ID3D11RenderTargetView *master,UINT w,UINT h,UINT frame,ID3D11ShaderResourceView *testInput=nullptr) {
        bool gold=stock==1;pass.w=w;pass.h=h;pass.frame=frame;pass.seed=seed;pass.pad=testInput?1:0;
        ctx->PSSetShaderResources(11,1,&testInput);
        stage(Input,0,w,h);int scene=0;
        if(params[13*4+2]>0){blur(0,2,w,h,mm(0,w),gold);stage(Softness,3,w,h,0,2);scene=3;}
        if(params[12*4+3]>0){
            if(gold){blur(scene,4,w,h,same(float(spatial[3]*w/36)),true);blur(scene,5,w,h,same(float(spatial[4]*w/36)),true);}
            else{
                pass.mode=0;stage(HaloSource,4,w,h,scene);blur(4,5,w,h,same(float(spatial[3]*w/36)),false);
                pass.mode=1;stage(HaloSource,4,w,h,scene);blur(4,2,w,h,same(float(spatial[4]*w/36)),false);
                // Narrow halo is in 5; wide halo is in 2.
            }
            stage(Halation,6,w,h,scene,gold?4:5,gold?5:2);
        }else{auto &capture=image(6,w,h);unbind();ctx->CopyResource(capture.tex.Get(),images[scene].tex.Get());}
        stage(Density,7,w,h,6);int density=7;
        if(params[14*4]!=0||params[14*4+1]!=0||params[14*4+2]!=0){blur(7,4,w,h,same(float(spatial[5]*w/36)),gold);stage(Adjacency,8,w,h,7,4);density=8;}
        if(params[14*4+3]>0){
            stage(Noise,0,w,h);blur(0,2,w,h,mm(6,w),gold);int noise=2;
            if(!gold){blur(0,5,w,h,mm(9,w),false);stage(NoiseMix,3,w,h,2,5);noise=3;}
            UINT sw=w,sh=h;int level=0;ID3D11ShaderResourceView *sum=images[noise].srv.Get(),*square=nullptr;
            do{
                if(level>=int(reductions.size()))reductions.emplace_back();auto &r=reductions[level];UINT dw=(sw+15)/16,dh=(sh+15)/16;ensure(r[0],dw,dh);ensure(r[1],dw,dh);
                pass.w=sw;pass.h=sh;pass.mode=level==0?0:1;draw(Stats,r[0].rtv.Get(),dw,dh,sum,square,nullptr,nullptr,r[1].rtv.Get());
                sum=r[0].srv.Get();square=r[1].srv.Get();sw=dw;sh=dh;level++;
            }while(sw>1||sh>1);
            pass.w=w;pass.h=h;auto &out=image(9,w,h);draw(Grain,out.rtv.Get(),w,h,images[density].srv.Get(),images[noise].srv.Get(),sum,square);density=9;
        }
        if(spatial[12]>.05){blur(density,10,w,h,same(float(spatial[12])),gold);density=10;}
        stage(Render,11,w,h,density);
        int bloom=-1;
        if(params[49*4]>0){stage(BloomSource,0,w,h,11);blur(0,2,w,h,same(params[49*4+1]*w/3840),true);bloom=2;}
        draw(Finish,master,w,h,images[11].srv.Get(),bloom<0?nullptr:images[bloom].srv.Get());
        ID3D11ShaderResourceView *nil=nullptr;ctx->PSSetShaderResources(11,1,&nil);
    }
};
