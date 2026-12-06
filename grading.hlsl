Texture2D ytex:register(t0);
Texture2D uvtex:register(t1);
Texture1D curve:register(t2);
Texture2D master:register(t3);
SamplerState samp:register(s0);
cbuffer Config:register(b0) {
 int profile; int tenbit; float2 uvscale;
 float4 g0; // exposure, brightness, contrast, saturation
 float4 g1; // vibrance, highlights, shadows, whites
 float4 g2; // blacks, kelvin, tint, sharpness
 float4 row0; float4 row1; float4 row2;
 float2 texel; int bypass; int hdr;
 float4 previewView; // source UV offset xy, visible UV extent zw; preview only
};
static const float3 luma=float3(.2627,.6780,.0593);
static const float3x3 to2020=float3x3(.6274039,.3292830,.0433131,.0690973,.9195404,.0113623,.0163914,.0880133,.8955953);
static const float3x3 to709=float3x3(1.660491,-.587641,-.072850,-.124550,1.132900,-.008349,-.018151,-.100579,1.118730);
struct V { float4 p:SV_Position; float2 uv:TEXCOORD; };
V vertex(uint id:SV_VertexID) { V o; o.uv=float2((id<<1)&2,id&2); o.p=float4(o.uv*float2(2,-2)+float2(-1,1),0,1); return o; }
float3 pq(float3 v) { float3 p=pow(max(v,0),1.0/78.84375); return 10000*pow(max(p-.8359375,0)/max(18.8515625-18.6875*p,.00001),1.0/.1593017578); }
float3 hlgInverse(float3 v) { return lerp(v*v/3,(exp((v-.55991073)/.17883277)+.28466892)/12,step(.5,v)); }
float3 hlgEncode(float3 nits) {
 float3 display=max(nits/1000,0); float yd=max(dot(display,luma),1e-10);
 float3 scene=display/pow(yd,1.0-1.0/1.2);
 return saturate(lerp(sqrt(3*scene),.17883277*log(max(12*scene-.28466892,1e-10))+.55991073,step(1.0/12,scene)));
}
float3 inv709(float3 v) { return lerp(v/4.5,pow(max((v+.099)/1.099,0),1/.45),step(.081,v)); }
float neutralCurve(float v) { return curve.SampleLevel(samp,(saturate(v)*4096+.5)/4097,0).r; }
float3 inputAt(float2 uv) {
 float2 pos=clamp(uv,texel*.5,1-texel*.5)*uvscale;
 float y=ytex.SampleLevel(samp,pos,0).r; float2 cc=uvtex.SampleLevel(samp,pos,0).rg;
 if(tenbit==1) { y=(y*65535-4096)/56064; cc=(cc*65535-32768)/57344; }
 else { y=(y*255-16)/219; cc=(cc*255-128)/224; }
 float3 c;
 if(profile==1 || profile==4) c=float3(y+1.5748*cc.y,y-.187324*cc.x-.468124*cc.y,y+1.8556*cc.x);
 else c=float3(y+1.4746*cc.y,y-.164553*cc.x-.571353*cc.y,y+1.8814*cc.x);
 if(profile==1) return mul(to2020,inv709(c))*203;
 if(profile==2) { float3 scene=hlgInverse(max(c,0)); return 1000*scene*pow(max(dot(scene,luma),1e-10),.2); }
 if(profile==3) return pq(c);
 float3 expanded=float3(neutralCurve(c.r),neutralCurve(c.g),neutralCurve(c.b));
 return float3(dot(row0.xyz,expanded),dot(row1.xyz,expanded),dot(row2.xyz,expanded))*203;
}
float3 bounded(float3 c) {
 // Reduce chroma toward neutral to keep the 1000-nit master in gamut.
 float y=max(dot(c,luma),0); if(y<1e-8) return 0;
 float lo=min(c.r,min(c.g,c.b)); float s=lo<0?saturate(y/(y-lo)):1;
 c=lerp(y.xxx,c,s);
 float mapped=y>750?750+250*(1-exp(-(y-750)/250)):y;
 c*=mapped/y;
 float hi=max(c.r,max(c.g,c.b));
 if(hi>1000) c=lerp(mapped.xxx,c,saturate((1000-mapped)/max(hi-mapped,1e-6)));
 return clamp(c,0,1000);
}
float4 gradePixel(V i):SV_Target {
 float3 c=inputAt(i.uv);
 bool hasGrade=any(abs(g0-float4(0,0,1,1))>1e-6)||any(abs(g1)>1e-6)||any(abs(g2-float4(0,6500,0,0))>1e-6);
 if(bypass==0 && hasGrade) {
   if(g2.w>0) { float3 avg=(inputAt(i.uv+float2(texel.x,0))+inputAt(i.uv-float2(texel.x,0))+inputAt(i.uv+float2(0,texel.y))+inputAt(i.uv-float2(0,texel.y)))*.25; c+=(c-avg)*g2.w; }
   c*=exp2(g0.x);
   float warm=log(max(g2.y,1000)/6500.0);
   c*=float3(exp(-.5*warm+.15*g2.z),exp(-.15*g2.z),exp(.5*warm+.15*g2.z));
   float y=max(dot(c,luma),0); float t=saturate(y/203);
   float weightShadow=1-smoothstep(0,1,t); float weightHigh=smoothstep(.3,3,y/203);
   float target=max(0,36.54*pow(max(y/36.54,1e-8),g0.z)+g0.y*40.6);
   target*=exp2(g1.y*weightHigh+g1.z*weightShadow+g1.w*saturate(y/750));
   target=max(0,target+g2.x*10*(1-saturate(y/203)));
   c=y>1e-6?c*(target/y):target.xxx;
   float mx=max(c.r,max(c.g,c.b)),mn=min(c.r,min(c.g,c.b));
   float chroma=(mx-mn)/max(mx,1e-6);
   c=target.xxx+(c-target.xxx)*max(0,g0.w+g1.x*(1-saturate(chroma)));
 }
 return float4(bounded(c),1);
}
float4 previewPixel(V i):SV_Target {
 // Engines opened before the navigation update have no preview constants.
 float2 uv=all(previewView.zw>0)?previewView.xy+i.uv*previewView.zw:i.uv;
 float3 c=master.SampleLevel(samp,uv,0).rgb;
 if(hdr==0) { float y=max(dot(c,luma),1e-8); c*=((y/(1+y/100))/y); c=saturate(mul(to709,c)/100)*80; }
 else c=mul(to709,c);
 return float4(c/80,1);
}
float3 signalAt(float2 uv) { return hlgEncode(master.SampleLevel(samp,uv,0).rgb); }
float4 exportY(V i):SV_Target {
 float y=dot(signalAt(i.uv),luma);
 return float4(round(64+876*saturate(y))*64/65535,0,0,1);
}
float4 exportUV(V i):SV_Target {
 uint w,h; master.GetDimensions(w,h); float2 d=float2(.5/w,.5/h);
 float3 c=(signalAt(i.uv+d)+signalAt(i.uv-d)+signalAt(i.uv+float2(d.x,-d.y))+signalAt(i.uv+float2(-d.x,d.y)))*.25;
 float y=dot(c,luma); float2 uv=float2((c.b-y)/1.8814,(c.r-y)/1.4746);
 return float4(round(512+896*clamp(uv,-.5,.5))*64/65535,0,1);
}
