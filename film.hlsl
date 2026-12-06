// Multipass film stages. b0 and the camera/HLG helpers are in grading.hlsl.
Texture2D<float4> filmA:register(t4);
Texture2D<float4> filmB:register(t5);
Texture2D<float4> filmC:register(t6);
Texture2D<float4> filmD:register(t7);
Texture1D<float4> scanTable:register(t8);
Texture1D<float> filmCurve:register(t9);
Texture2D<float4> captureScene:register(t10);
Texture2D<float4> validationInput:register(t11); // Explicit test-only upload.
cbuffer Film:register(b1) { float4 f[64]; };
cbuffer FilmPass:register(b2) {
 uint fw,fh,frameIndex,grainSeed;
 int radius,axis,passMode,reserved;
 float4 weights[1025];
};
float3 fm(float3 x,int start) { return float3(dot(f[start].xyz,x),dot(f[start+1].xyz,x),dot(f[start+2].xyz,x)); }
float3 positiveGamut(float3 c) {
 float y=dot(c,luma),mn=min(c.x,min(c.y,c.z));
 return y<=0?0:max(y+saturate(y/max(y-mn,1e-12))*(c-y),0);
}
float3 softGamut(float3 c,float upper,float tau) {
 float y=clamp(dot(c,luma),0,upper);float3 d=c-y;
 float3 ratios=max(d/max(upper-y,1e-12),-d/max(y,1e-12));
 float r=max(ratios.x,max(ratios.y,ratios.z));float e=max(r-tau,0),span=1-tau;
 float scale=r>tau?(tau+span*e/sqrt(span*span+e*e))/max(r,1e-12):1;
 return clamp(y+scale*d,0,upper);
}
float fc(float v) {
 if(v<0)return max(f[34].w+v*f[34].x,0);
 if(v>1)return max(f[34].z+(v-1)*f[34].y,0);
 return filmCurve.SampleLevel(samp,(v*4096+.5)/4097,0);
}
float3 filmCamera(float2 uv) {
 float3 v;
 if(reserved==1)v=validationInput.SampleLevel(samp,uv,0).rgb;
 else {
 float2 pos=clamp(uv,texel*.5,1-texel*.5)*uvscale;
 float y=ytex.SampleLevel(samp,pos,0).r;float2 cc=uvtex.SampleLevel(samp,pos,0).rg;
 if(tenbit==1){y=(y*65535-4096)/56064;cc=(cc*65535-32768)/57344;}
 else{y=(y*255-16)/219;cc=(cc*255-128)/224;}
 v=float3(y+1.5748*cc.y,y-.187324*cc.x-.468124*cc.y,y+1.8556*cc.x);
 }
 float3 e=float3(fc(v.r),fc(v.g),fc(v.b));float3 roots=sqrt(max(e*e.yzx,0));
 // Polynomial order: sqrt(RG), sqrt(GB), sqrt(RB).
 float3 cross=float3(roots.x,roots.y,roots.z);
 float3 c=float3(dot(f[28].xyz,e)+dot(f[29].xyz,cross),dot(f[30].xyz,e)+dot(f[31].xyz,cross),dot(f[32].xyz,e)+dot(f[33].xyz,cross));
 c=positiveGamut(c);float r=saturate(dot(c,luma)/.18);
 return c*exp2(f[0].w*(1-r)*(1-r))*203;
}
float4 filmInput(V i):SV_Target {
 float3 c=filmCamera(i.uv);
 bool changed=any(abs(g0-float4(0,0,1,1))>1e-6)||any(abs(g1)>1e-6)||any(abs(g2-float4(0,6500,0,0))>1e-6);
 if(changed){
  if(g2.w>0){float3 avg=(filmCamera(i.uv+float2(texel.x,0))+filmCamera(i.uv-float2(texel.x,0))+filmCamera(i.uv+float2(0,texel.y))+filmCamera(i.uv-float2(0,texel.y)))*.25;c+=(c-avg)*g2.w;}
  c*=exp2(g0.x);float warm=log(max(g2.y,1000)/6500.0);
  c*=float3(exp(-.5*warm+.15*g2.z),exp(-.15*g2.z),exp(.5*warm+.15*g2.z));
  float y=max(dot(c,luma),0),t=saturate(y/203);
  float target=max(0,36.54*pow(max(y/36.54,1e-8),g0.z)+g0.y*40.6);
  target*=exp2(g1.y*smoothstep(.3,3,y/203)+g1.z*(1-smoothstep(0,1,t))+g1.w*saturate(y/750));
  target=max(0,target+g2.x*10*(1-saturate(y/203)));c=y>1e-6?c*(target/y):target.xxx;
  float mx=max(c.r,max(c.g,c.b)),mn=min(c.r,min(c.g,c.b));float chroma=(mx-mn)/max(mx,1e-6);
  c=target+(c-target)*max(0,g0.w+g1.x*(1-saturate(chroma)));
 }
 return float4(positiveGamut(c/203)*exp2(f[0].y),1);
}
int mirror(int x,int n){if(n<=1)return 0;int period=2*n-2;x=((x%period)+period)%period;return x<n?x:period-x;}
float4 filmBlur(V i):SV_Target {
 int2 p=int2(i.p.xy);float3 result=0;
 [loop]for(int k=-radius;k<=radius;k++){
  int2 q=p+(axis==0?int2(k,0):int2(0,k));q=int2(mirror(q.x,fw),mirror(q.y,fh));
  result+=filmA.Load(int3(q,0)).rgb*weights[k+radius].rgb;
 }
 return float4(result,1);
}
float4 filmSoftness(V i):SV_Target {int3 p=int3(i.p.xy,0);return float4(lerp(filmA.Load(p).rgb,filmB.Load(p).rgb,f[13].z),1);}
float4 filmHaloSource(V i):SV_Target {float3 c=filmA.Load(int3(i.p.xy,0)).rgb;return float4(dot(c,passMode==0?f[35].xyz:f[36].xyz).xxx,1);}
float4 filmHalation(V i):SV_Target {
 int3 p=int3(i.p.xy,0);float3 c=filmA.Load(p).rgb,halo=f[13].x*filmB.Load(p).rgb+f[13].y*filmC.Load(p).rgb;
 float3 a=1-exp(-f[12].xyz*f[12].w);
 return float4(f[0].x==1?c*(1-a)+halo*a:c+halo*f[12].xyz*f[12].w,1);
}
float3 sp(float3 x,float3 k){float3 z=k*x;return (max(z,0)+log(1+exp(-abs(z))))/k;}
float4 filmDensity(V i):SV_Target {float3 x=log10(max(filmA.Load(int3(i.p.xy,0)).rgb,1e-8)/.18);return float4(f[1].xyz+f[2].xyz*(sp(x-f[3].xyz,f[5].xyz)-sp(x-f[4].xyz,f[6].xyz)),1);}
float4 filmAdjacency(V i):SV_Target {int3 p=int3(i.p.xy,0);float3 d=filmA.Load(p).rgb;return float4(d+(d-filmB.Load(p).rgb)*f[14].xyz,1);}
uint hash(uint x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
float normal(uint x){float u=(hash(x)+.5)/4294967296.0,v=(hash(x^0x68bc21eb)+.5)/4294967296.0;return sqrt(-2*log(max(u,1e-9)))*cos(6.28318530718*v);}
float4 filmNoise(V i):SV_Target {uint2 p=uint2(i.p.xy);uint n=hash(p.x+p.y*fw)^hash(frameIndex)^hash(grainSeed)^hash((uint)f[0].x);return float4(normal(n),normal(n^0xa511e9b3),normal(n^0x63d83595),1);}
float4 filmNoiseMix(V i):SV_Target {int3 p=int3(i.p.xy,0);return float4(.72*filmA.Load(p).rgb+.28*filmB.Load(p).rgb,1);}
struct Stats {float4 sum:SV_Target0;float4 square:SV_Target1;};
Stats filmStats(V i){
 Stats s;s.sum=0;s.square=0;int2 base=int2(i.p.xy)*16;
 [loop]for(int y=0;y<16;y++)[loop]for(int x=0;x<16;x++){
  int2 p=base+int2(x,y);if(p.x>=fw||p.y>=fh)continue;
  float4 a=filmA.Load(int3(p,0));
  if(passMode==0){s.sum+=float4(a.rgb,1);s.square+=float4(a.rgb*a.rgb,0);}
  else{s.sum+=a;s.square+=filmB.Load(int3(p,0));}
 }return s;
}
float4 filmGrain(V i):SV_Target {
 int3 p=int3(i.p.xy,0);float3 d=filmA.Load(p).rgb;float4 stats=filmC.Load(int3(0,0,0));
 float3 mean=stats.rgb/max(stats.w,1),variance=max(filmD.Load(int3(0,0,0)).rgb/max(stats.w,1)-mean*mean,1e-12);
 float3 z=(filmB.Load(p).rgb-mean)*rsqrt(variance);z=fm(z,16);float3 factor;
 if(f[0].x==1){
  float3 stops=clamp(log2(max(captureScene.Load(p).rgb,1e-8)/.18),-10,10);
  factor=.62+.38/(1+exp((stops-1)/1.6))+.2*exp(-.5*pow((stops+1.3)/1.35,2));
  float3 t=saturate((d-f[1].xyz)/(.06*f[19].xyz));factor*=t*t*(3-2*t);
 }else{
  // Ektar's unequal toe/shoulder softness has the same asymptotic density bounds.
  float3 n=saturate((d-f[1].xyz)/f[19].xyz);
  factor=.48+.38/(1+exp((n-.68)/.14))+.28*exp(-.5*pow((n-.34)/.24,2));
 }
 return float4(d+z*factor*f[15].xyz*f[14].w,1);
}
float3 ektarColor(float3 c){
 float3 lms=pow(max(fm(max(c,0),37),0),1.0/3);float3 lab=fm(lms,43);
 float L=lab.x,a=lab.y,b=lab.z,C2=a*a+b*b,C=sqrt(C2),u=a/max(C,1e-6),v=b/max(C,1e-6);
 float ln=saturate(L),omega=C2/(C2+.000324)*saturate(4*ln*(1-.65*ln));
 float wr=exp(6*(u*.91354546+v*.40673664-1)),ws=exp(10*(u*.60181502+v*.79863551-1));
 float wa=exp(5*(u*.20791169+v*.97814760-1)),wg=exp(4.5*(u*-.76604444+v*.64278761-1)),wb=exp(5*(u*-.25881905+v*-.96592583-1));
 float guard=1-.70*ws,cs=1+omega*(.10*wr*guard+.05*wa*guard+.06*wg+.11*wb);
 float dh=omega*(-.032*wr*guard-.024*wa*guard+.030*wg-.042*wb),t=.5*dh,den=1+t*t,co=(1-t*t)/den,si=2*t/den;
 float hk=omega*min(C,.25)*(.22*wb+.12*wr*guard+.10*wg);
 float3 lab2=float3(L*(1-hk),(a*co-b*si)*cs,(b*co+a*si)*cs);
 float3 lm=max(fm(lab2,46),0);return max(fm(lm*lm*lm,40),0);
}
float4 filmRender(V i):SV_Target {
 float3 d=filmA.Load(int3(i.p.xy,0)).rgb,positive;
 if(f[0].x==1){
  float3 t=saturate((d-f[1].xyz)/f[19].xyz);
  positive=float3(scanTable.SampleLevel(samp,(t.x*16383+.5)/16384,0).r,scanTable.SampleLevel(samp,(t.y*16383+.5)/16384,0).g,scanTable.SampleLevel(samp,(t.z*16383+.5)/16384,0).b);
  positive*=exp2(f[0].z);float y=dot(positive,luma);float3 warm=fm(positive,9);warm*=y/max(dot(warm,luma),1e-12);
  float envelope=y/(y+.02)/(1+pow(y/2,2));positive+=f[26].z*envelope*(warm-positive);positive=y+f[26].w*(positive-y);
  y=max(dot(positive,luma),0);float v=pow(y,f[26].x);float lum=f[25].x+(f[25].w-f[25].x)*v/(v+f[26].y);
  float h=saturate((lum-f[25].z)/(f[25].w-f[25].z));float desat=1-.45*h*h*(3-2*h);
  float3 display=lum+(positive-y)*(lum-f[25].x)/max(y,1e-12)*desat;
  float sy=pow(max(dot(display,luma),0)/1000,1.0/1.2);float3 scene=softGamut(display*sy/max(dot(display,luma),1e-12),1,.8);
  return float4(1000*scene*pow(max(dot(scene,luma),1e-12),.2),1);
 }
 float3 u=clamp((d-f[7].xyz)/f[8].xyz,-16,16),p0=.18*exp2(u);
 positive=max(f[20].w+(p0-f[20].xyz)*(.18-f[20].w)/max(.18-f[20].xyz,1e-6),1e-8);
 float y0=max(dot(positive,luma),1e-8);float uy=log2(y0/.18);float3 du=clamp(log2(positive/.18)-uy,-6,6);
 float env=exp(-.5*pow((uy-f[21].y)/max(f[21].z,.25),2));float3 un=clamp(uy+(1+(f[21].x-1)*env)*du+env*fm(du,22),-16,16);
 positive=.18*exp2(un);positive*=y0/max(dot(positive,luma),1e-8);positive*=exp2(f[0].z);
 positive=positiveGamut(fm(positive,9));float y=dot(positive,luma);
 const float diffuseScene=.26496256;float span=1/diffuseScene-1;
 float rolled=y<=1?y:1+span*(1-exp(-(y-1)/span));float3 per=lerp(positive,1+span*(1-exp(-(positive-1)/span)),step(1,positive));
 float alpha=.45*f[21].w;float3 shouldered=alpha*per+(1-alpha)*positive*rolled/max(y,1e-12);
 float3 scene=softGamut(ektarColor(shouldered),1/diffuseScene,.82)*diffuseScene;
 return float4(1000*scene*pow(max(dot(scene,luma),1e-12),.2),1);
}
float4 filmBloomSource(V i):SV_Target {float3 c=filmA.Load(int3(i.p.xy,0)).rgb;float y=dot(c,luma),excess=max(y-f[49].z,0);return float4(c*excess/max(y,1e-12),1);}
float4 filmFinish(V i):SV_Target {
 int3 p=int3(i.p.xy,0);float3 c=filmA.Load(p).rgb;
 if(f[49].x>0)c+=filmB.Load(p).rgb*f[49].x;
 float r=length((i.uv-.5)*1.41421356);float v=smoothstep(f[50].y,f[50].y+f[50].z,r);
 c*=1-f[50].x*v;
 // Preserve the stock output exactly when the extra effects are off.
 if(f[49].x>0)c=softGamut(c,1000,.98);
 return float4(clamp(c,0,1000),1);
}
