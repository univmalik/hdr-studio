#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
#include <cstdint>

using Microsoft::WRL::ComPtr;
namespace py = pybind11;

static void check(HRESULT hr, const char* where) {
    if (FAILED(hr)) throw std::runtime_error(std::string(where) + " (HRESULT " + std::to_string(static_cast<unsigned long>(hr)) + ")");
}

class Preview {
    HWND hwnd_;
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<IDXGISwapChain1> chain_;
    ComPtr<ID3D11RenderTargetView> target_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    UINT width_ = 0, height_ = 0;
    bool hdr_ = false;

    void update_target() {
        ComPtr<ID3D11Texture2D> back;
        check(chain_->GetBuffer(0, IID_PPV_ARGS(&back)), "GetBuffer");
        check(device_->CreateRenderTargetView(back.Get(), nullptr, &target_), "CreateRenderTargetView");
    }
    void refresh_output() {
        ComPtr<IDXGIOutput> output;
        hdr_ = false;
        if (SUCCEEDED(chain_->GetContainingOutput(&output))) {
            ComPtr<IDXGIOutput6> output6;
            if (SUCCEEDED(output.As(&output6))) {
                DXGI_OUTPUT_DESC1 desc{};
                if (SUCCEEDED(output6->GetDesc1(&desc)))
                    hdr_ = desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            }
        }
    }
public:
    explicit Preview(std::uintptr_t handle) : hwnd_(reinterpret_cast<HWND>(handle)) {
        if (!IsWindow(hwnd_)) throw std::runtime_error("Invalid preview window");
        D3D_FEATURE_LEVEL actual{};
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            levels, 2, D3D11_SDK_VERSION, &device_, &actual, &context_), "D3D11CreateDevice");
        ComPtr<IDXGIDevice> dxgi; check(device_.As(&dxgi), "IDXGIDevice");
        ComPtr<IDXGIAdapter> adapter; check(dxgi->GetAdapter(&adapter), "GetAdapter");
        ComPtr<IDXGIFactory2> factory; check(adapter->GetParent(IID_PPV_ARGS(&factory)), "GetFactory");
        RECT rect{}; GetClientRect(hwnd_, &rect);
        width_ = (std::max)(1L, rect.right); height_ = (std::max)(1L, rect.bottom);
        DXGI_SWAP_CHAIN_DESC1 desc{}; desc.Width=width_; desc.Height=height_;
        desc.Format=DXGI_FORMAT_R16G16B16A16_FLOAT; desc.SampleDesc.Count=1;
        desc.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT; desc.BufferCount=2;
        desc.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD; desc.Scaling=DXGI_SCALING_STRETCH;
        check(factory->CreateSwapChainForHwnd(device_.Get(), hwnd_, &desc, nullptr, nullptr, &chain_), "CreateSwapChainForHwnd");
        ComPtr<IDXGISwapChain3> chain3; check(chain_.As(&chain3), "IDXGISwapChain3");
        UINT support=0; check(chain3->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, &support), "CheckColorSpaceSupport");
        if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) throw std::runtime_error("scRGB presentation is not supported");
        check(chain3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709), "SetColorSpace1");
        const char* shader = R"(
        struct V { float4 p:SV_Position; float2 uv:TEXCOORD; };
        V vertex(uint id:SV_VertexID) { V o; o.uv=float2((id << 1) & 2, id & 2); o.p=float4(o.uv*float2(2,-2)+float2(-1,1),0,1); return o; }
        float4 pixel(V i):SV_Target { float x=saturate(i.uv.x); float y=saturate(i.uv.y); float v;
          if(y<0.52) { if(x<0.25) v=1.0; else if(x<0.5) v=2.5375; else if(x<0.75) v=5.0; else v=12.5; }
          else v=x*12.5; return float4(v,v,v,1); }
        )";
        ComPtr<ID3DBlob> vb,pb,errors;
        check(D3DCompile(shader, strlen(shader), nullptr, nullptr, nullptr, "vertex", "vs_4_0", 0, 0, &vb, &errors), "Vertex shader compile");
        check(D3DCompile(shader, strlen(shader), nullptr, nullptr, nullptr, "pixel", "ps_4_0", 0, 0, &pb, &errors), "Pixel shader compile");
        check(device_->CreateVertexShader(vb->GetBufferPointer(), vb->GetBufferSize(), nullptr, &vs_), "CreateVertexShader");
        check(device_->CreatePixelShader(pb->GetBufferPointer(), pb->GetBufferSize(), nullptr, &ps_), "CreatePixelShader");
        update_target(); refresh_output();
    }
    void render() {
        RECT rect{}; GetClientRect(hwnd_, &rect);
        UINT w=(std::max)(1L, rect.right), h=(std::max)(1L, rect.bottom);
        if (w != width_ || h != height_) {
            context_->OMSetRenderTargets(0, nullptr, nullptr); target_.Reset();
            check(chain_->ResizeBuffers(0,w,h,DXGI_FORMAT_UNKNOWN,0), "ResizeBuffers");
            width_=w; height_=h; update_target();
        }
        refresh_output();
        D3D11_VIEWPORT viewport{0,0,static_cast<float>(width_),static_cast<float>(height_),0,1};
        context_->RSSetViewports(1,&viewport); ID3D11RenderTargetView* t=target_.Get();
        context_->OMSetRenderTargets(1,&t,nullptr);
        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context_->VSSetShader(vs_.Get(),nullptr,0); context_->PSSetShader(ps_.Get(),nullptr,0);
        context_->Draw(3,0); check(chain_->Present(1,0), "Present");
    }
    bool hdr_active() const { return hdr_; }
};

PYBIND11_MODULE(hdr_native, m) {
    py::class_<Preview>(m,"Preview").def(py::init<std::uintptr_t>()).def("render",&Preview::render).def_property_readonly("hdr_active",&Preview::hdr_active);
}
