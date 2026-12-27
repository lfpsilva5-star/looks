/* Estúdio: transforma a foto da roupa em foto de loja, dentro do próprio aparelho.
   1. recorta com o modelo U²-Net leve (modelo/u2netp.onnx, licença Apache 2.0);
   2. refina o contorno pela cor; 3. atenua amassados e sombras; 4. centraliza a peça.
   Uso: await Estudio.prepara(canvas, {ferro: 0|1|2, liso: boolean}) -> canvas transparente, ou null se não achou a peça. */
const Estudio=(()=>{
const ORT="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",N=320;
let sessao=null;
const respira=()=>new Promise(r=>setTimeout(r));
function carregaModelo(){return sessao??=(async()=>{
  if(!self.ort)await new Promise((ok,x)=>{const s=document.createElement("script");s.src=ORT+"ort.wasm.min.js";s.onload=ok;s.onerror=x;document.head.append(s)});
  const pega=async u=>{const r=await fetch(u);if(!r.ok)throw Error(u+" "+r.status);return r.arrayBuffer()};
  const[w,m]=await Promise.all([pega("modelo/ort.wasm"),pega("modelo/u2netp.onnx")]);
  ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=w;ort.env.wasm.wasmPaths={mjs:ORT+"ort-wasm-simd-threaded.mjs"};
  return ort.InferenceSession.create(m,{executionProviders:["wasm"]})})().catch(e=>{sessao=null;throw e})}

/* média numa janela (2r+1)², com soma corrida: custo igual para qualquer raio */
function media(a,w,h,r){const t=new Float32Array(a.length),o=new Float32Array(a.length);
  for(let y=0;y<h;y++){let s=0,n=0;const k=y*w;for(let x=0;x<Math.min(r,w);x++){s+=a[k+x];n++}
    for(let x=0;x<w;x++){if(x+r<w){s+=a[k+x+r];n++}if(x-r-1>=0){s-=a[k+x-r-1];n--}t[k+x]=s/n}}
  const s=new Float64Array(w);let n=0;for(let y=0;y<Math.min(r,h);y++){n++;for(let x=0;x<w;x++)s[x]+=t[y*w+x]}
  for(let y=0;y<h;y++){if(y+r<h){n++;const k=(y+r)*w;for(let x=0;x<w;x++)s[x]+=t[k+x]}
    if(y-r-1>=0){n--;const k=(y-r-1)*w;for(let x=0;x<w;x++)s[x]-=t[k+x]}for(let x=0;x<w;x++)o[y*w+x]=s[x]/n}
  return o}
const mul=(a,b)=>{const o=new Float32Array(a.length);for(let i=0;i<o.length;i++)o[i]=a[i]*b[i];return o};

async function mascara(c){
  const s=await carregaModelo(),k=document.createElement("canvas");k.width=k.height=N;
  const g=k.getContext("2d",{willReadFrequently:true});g.imageSmoothingQuality="high";g.drawImage(c,0,0,N,N);
  const d=g.getImageData(0,0,N,N).data,n=N*N,x=new Float32Array(3*n);let mx=1;
  for(let i=0;i<d.length;i++)if(i%4<3&&d[i]>mx)mx=d[i];
  for(let i=0;i<n;i++){x[i]=(d[i*4]/mx-.485)/.229;x[n+i]=(d[i*4+1]/mx-.456)/.224;x[2*n+i]=(d[i*4+2]/mx-.406)/.225}
  const r=await s.run({[s.inputNames[0]]:new ort.Tensor("float32",x,[1,3,N,N])}),p=Float32Array.from(r[s.outputNames[0]].data.subarray(0,n));
  let lo=1,hi=0;for(const v of p){if(v<lo)lo=v;if(v>hi)hi=v}if(hi<.4)return null;
  for(let i=0;i<n;i++)p[i]=(p[i]-lo)/(hi-lo);
  /* fica só com a peça principal e com partes de tamanho parecido (o outro pé do sapato) */
  const rot=new Int32Array(n),tam=[0],st=[];
  for(let i=0;i<n;i++)if(p[i]>.3&&!rot[i]){const id=tam.length;tam.push(0);rot[i]=id;st.push(i);
    while(st.length){const j=st.pop(),X=j%N;tam[id]++;for(const q of[X?j-1:-1,X<N-1?j+1:-1,j-N,j+N])if(q>=0&&q<n&&p[q]>.3&&!rot[q]){rot[q]=id;st.push(q)}}}
  const maior=Math.max(...tam);if(maior<n*.03||maior>n*.985)return null;
  for(let i=0;i<n;i++)if(!rot[i]||tam[rot[i]]<maior*.25)p[i]=0;
  return p}

function amplia(p,w,h){const o=new Float32Array(w*h);
  for(let y=0;y<h;y++){const v=Math.max(0,Math.min(N-1.001,(y+.5)*N/h-.5)),a=v|0,fy=v-a;
    for(let x=0;x<w;x++){const u=Math.max(0,Math.min(N-1.001,(x+.5)*N/w-.5)),b=u|0,fx=u-b,i=a*N+b;
      o[y*w+x]=(p[i]*(1-fx)+p[i+1]*fx)*(1-fy)+(p[i+N]*(1-fx)+p[i+N+1]*fx)*fy}}return o}

/* filtro guiado pela cor: faz a borda macia do modelo seguir a borda real do tecido */
function refina(p,R,G,B,w,h,r,eps){
  const f=a=>media(a,w,h,r),mr=f(R),mg=f(G),mb=f(B),mp=f(p),n=p.length;
  const rp=f(mul(R,p)),gp=f(mul(G,p)),bp=f(mul(B,p)),rr=f(mul(R,R)),rg=f(mul(R,G)),rb=f(mul(R,B)),gg=f(mul(G,G)),gb=f(mul(G,B)),bb=f(mul(B,B));
  const ar=new Float32Array(n),ag=new Float32Array(n),ab=new Float32Array(n),b0=new Float32Array(n);
  for(let i=0;i<n;i++){const a=rr[i]-mr[i]*mr[i]+eps,b=rg[i]-mr[i]*mg[i],c=rb[i]-mr[i]*mb[i],d=gg[i]-mg[i]*mg[i]+eps,e=gb[i]-mg[i]*mb[i],q=bb[i]-mb[i]*mb[i]+eps;
    const x=rp[i]-mr[i]*mp[i],y=gp[i]-mg[i]*mp[i],z=bp[i]-mb[i]*mp[i],A=d*q-e*e,BB=c*e-b*q,C=b*e-c*d,det=a*A+b*BB+c*C;
    ar[i]=(A*x+BB*y+C*z)/det;ag[i]=(BB*x+(a*q-c*c)*y+(b*c-a*e)*z)/det;ab[i]=(C*x+(b*c-a*e)*y+(a*d-b*b)*z)/det;
    b0[i]=mp[i]-ar[i]*mr[i]-ag[i]*mg[i]-ab[i]*mb[i]}
  const a=f(ar),b=f(ag),c=f(ab),d=f(b0),o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=a[i]*R[i]+b[i]*G[i]+c[i]*B[i]+d[i];return o}

/* suaviza variações fracas de luz e respeita as fortes (estampa, botão, costura), só dentro da peça */
function suaviza(l,m,w,h,r,eps){const nz=media(m,w,h,r),f=a=>{const o=media(mul(a,m),w,h,r);for(let i=0;i<o.length;i++)o[i]=nz[i]>1e-4?o[i]/nz[i]:0;return o};
  const u=f(l),v=f(mul(l,l)),a=new Float32Array(l.length),b=new Float32Array(l.length);
  for(let i=0;i<a.length;i++){const s=Math.max(0,v[i]-u[i]*u[i]);a[i]=s/(s+eps);b[i]=u[i]*(1-a[i])}
  const A=f(a),B=f(b),o=new Float32Array(l.length);for(let i=0;i<o.length;i++)o[i]=A[i]*l[i]+B[i];return o}

async function prepara(c,{ferro=1,liso=true}={}){
  const p=await mascara(c);if(!p)return null;await respira();
  const w=c.width,h=c.height,n=w*h,k=document.createElement("canvas");k.width=w;k.height=h;
  const x=k.getContext("2d",{willReadFrequently:true});x.drawImage(c,0,0);const im=x.getImageData(0,0,w,h),d=im.data;
  const R=new Float32Array(n),G=new Float32Array(n),B=new Float32Array(n);for(let i=0;i<n;i++){R[i]=d[i*4]/255;G[i]=d[i*4+1]/255;B[i]=d[i*4+2]/255}
  const e=Math.max(w,h)/760,al=refina(amplia(p,w,h),R,G,B,w,h,Math.round(9*e),2e-4);
  for(let i=0;i<n;i++){const t=Math.max(0,Math.min(1,(al[i]-.35)/.4));al[i]=t*t*(3-2*t)}
  await respira();
  /* na borda, troca a cor misturada com o fundo pela cor de dentro da peça */
  const miolo=media(al,w,h,2);for(let i=0;i<n;i++)miolo[i]=miolo[i]>.985?1:0;
  const rr=Math.round(6*e),q=media(miolo,w,h,rr);for(const C of[R,G,B]){const t=media(mul(C,miolo),w,h,rr);for(let i=0;i<n;i++)if(!miolo[i]&&al[i]>0&&q[i]>.01)C[i]=t[i]/q[i]}
  if(ferro){await respira();
    const l=new Float32Array(n);for(let i=0;i<n;i++)l[i]=Math.log(.299*R[i]+.587*G[i]+.114*B[i]+.03);
    const m=new Float32Array(n);for(let i=0;i<n;i++)m[i]=al[i]>.5?1:0;
    /* a força acompanha o contraste das dobras de cada peça: numa roupa branca ele é bem menor que numa escura */
    const r1=Math.round(20*e),u=media(l,w,h,r1),v2=media(mul(l,l),w,h,r1),dentro=media(m,w,h,r1),va=[];
    for(let i=0;i<n;i+=37)if(dentro[i]>.999)va.push(v2[i]-u[i]*u[i]);va.sort((a,b)=>a-b);
    const tip=va.length?va[va.length*.6|0]:.004,eps=liso?Math.max(.0012,Math.min(ferro>1?.09:.03,tip*(ferro>1?7:2.2))):ferro>1?.011:.004;let s=suaviza(l,m,w,h,r1,eps);if(ferro>1&&liso)s=suaviza(s,m,w,h,Math.round(34*e),eps*.7);
    await respira();
    const nm=media(m,w,h,1),fi=media(mul(l,m),w,h,1),rg=Math.round(110*e),ng=media(m,w,h,rg),gr=media(mul(s,m),w,h,rg);
    let tot=0,ct=0;for(let i=0;i<n;i++)if(m[i]){tot+=s[i];ct++}const mg=tot/ct,luz=liso?.55:.3,lim=ferro>1?.05:.08;
    for(let i=0;i<n;i++)if(al[i]>0){let v=s[i];if(m[i]){v+=Math.max(-lim,Math.min(lim,l[i]-fi[i]/nm[i]));v-=luz*(gr[i]/ng[i]-mg)}else v=l[i];
      const f=Math.min(Math.max(1,1/Math.max(R[i],G[i],B[i],.01)),Math.max(.45,Math.min(2.4,Math.exp(v-l[i]))));R[i]*=f;G[i]*=f;B[i]*=f}}
  /* roupa clara fotografada em luz fraca fica cinza: clareia até perto do branco */
  const his=new Uint32Array(256);let tt=0,x0=w,x1=0,y0=h,y1=0;
  for(let i=0;i<n;i++)if(al[i]>.5){his[Math.min(255,Math.max(0,(.299*R[i]+.587*G[i]+.114*B[i])*255|0))]++;tt++;const X=i%w,Y=i/w|0;if(X<x0)x0=X;if(X>x1)x1=X;if(Y<y0)y0=Y;if(Y>y1)y1=Y}
  if(tt<n*.03)return null;
  let ac=0,p95=255;while(p95>0&&(ac+=his[p95])<tt*.05)p95--;const ganho=p95>150?Math.max(1,Math.min(1.22,232/p95)):1;
  for(let i=0;i<n;i++){d[i*4]=R[i]*255*ganho;d[i*4+1]=G[i]*255*ganho;d[i*4+2]=B[i]*255*ganho;d[i*4+3]=al[i]*255}
  x.putImageData(im,0,0);
  const W=x1-x0+1,H=y1-y0+1,mar=Math.max(6,Math.round(Math.max(W,H)*.03)),o=document.createElement("canvas");o.width=W+2*mar;o.height=H+2*mar;
  const z=o.getContext("2d");z.drawImage(k,x0,y0,W,H,mar,mar,W,H);
  /* sombra leve por baixo, para roupa branca não sumir no fundo branco */
  const sb=document.createElement("canvas");sb.width=o.width;sb.height=o.height;const y=sb.getContext("2d");y.globalAlpha=.3;y.drawImage(o,0,0);y.globalAlpha=1;y.globalCompositeOperation="source-in";y.fillStyle="#2a1a22";y.fillRect(0,0,o.width,o.height);
  z.globalCompositeOperation="destination-over";const b=mar*.42;for(let j=0;j<8;j++){z.globalAlpha=.16;z.drawImage(sb,Math.cos(j*.785)*b*.6,Math.sin(j*.785)*b*.6+b*.3)}z.globalAlpha=1;return o}
return{prepara,aquece:()=>carregaModelo().then(()=>true,()=>false)}
})();
