// Shared by the offline browser app and the pixel-level parity check.
function prismPredict(gray, weights) {
  const size = 96, sample = [];
  let high = 0;
  for(let y=0;y<size;y++) for(let x=0;x<size;x++){
    const v=gray[y*size+x];high=Math.max(high,v);
    if(y%4===0 && x%4===0)sample.push(v);
  }
  sample.sort((a,b)=>a-b);
  const bg=(sample[287]+sample[288])/2, norm=new Float32Array(9216);
  const metal=new Float32Array(9216);
  let mass=0,sx=0,sy=0,sxx=0,syy=0;
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const i=y*size+x,n=Math.max(-.65,Math.min(1,(gray[i]-bg)/Math.max(30,high-bg)));
    norm[i]=n;const w=Math.max(n-.49,0)**2;metal[i]=w;
    mass+=w;sx+=x*w;sy+=y*w;sxx+=x*x*w;syy+=y*y*w;
  }
  mass=Math.max(mass,1e-5);
  let cx=sx/mass,cy=sy/mass;
  const trans=syy/mass-cy*cy>sxx/mass-cx*cx;
  if(trans)[cx,cy]=[cy,cx];
  const side=[[0,0,0,0],[0,0,0,0]];
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const w=metal[trans?x*size+y:y*size+x], a=side[Number(x>=cx)];
    a[0]+=w;a[1]+=w*x;a[2]+=w*y;a[3]+=w*y*y;
  }
  function pixel(x,y){
    x=Math.max(0,Math.min(95,Math.round(x)));y=Math.max(0,Math.min(95,Math.round(y)));
    const n=norm[trans?x*size+y:y*size+x];
    return Math.floor(Math.max(0,Math.min(255,(n+.65)*150)))/128-.76;
  }
  function head(input,prefix){
    const [w,b,v,c]=[0,1,2,3].map(i=>weights[prefix+i]);
    const h=Float64Array.from(b),raw=Float64Array.from(c);
    for(let i=0;i<input.length;i++)for(let j=0;j<h.length;j++)h[j]+=input[i]*w[i*h.length+j];
    for(let j=0;j<h.length;j++)for(let k=0;k<5;k++)raw[k]+=Math.max(0,h[j])*v[j*5+k];
    return raw;
  }
  const global=[];
  for(let y=-32;y<32;y+=2)for(let x=-32;x<32;x+=2)global.push(pixel(cx+x,cy+y));
  const shift=head(global,'s');let best=null,bestAnchor=null;
  for(const [mass,sx,sy,sy2] of side){
    const m=Math.max(mass,1e-5),x=sx/m,y=sy/m;
    const pitch=Math.min(8.5,Math.max(5.8,Math.sqrt(Math.max(0,sy2/m-y*y)/2.916667)));
    for(let j=-2;j<=2;j++){
      const yc=y+j*pitch, patch=[];
      for(let v=-6;v<=6;v++)for(let u=-6;u<=6;u++)patch.push(pixel(x+u,yc+v));
      const raw=head(patch,'b');
      if(!best||raw[0]>best[0]){best=raw;bestAnchor=[x-4.5,yc-6,x+4.5,yc+6];}
    }
  }
  const scores=[shift[0],best[0]].map(v=>1/(1+Math.exp(-Math.max(-30,Math.min(30,v)))));
  const margins=scores.map((p,k)=>{
    p=Math.max(1e-6,Math.min(1-1e-6,p));const t=weights.thresholds[k];
    return Math.log(p/(1-p))-Math.log(t/(1-t));
  });
  const cls=margins[1]>margins[0]?2:1,raw=cls===1?shift:best;
  const anchor=cls===1?[cx-26,cy-24,cx+26,cy+24]:bestAnchor;
  let box=anchor.map((v,k)=>Math.max(0,Math.min(96,v+raw[k+1]*8)));
  box[0]=Math.min(95,box[0]);box[1]=Math.min(95,box[1]);
  box[2]=Math.max(box[0]+1,box[2]);box[3]=Math.max(box[1]+1,box[3]);
  if(trans)box=[box[1],box[0],box[3],box[2]];
  const margin=Math.max(...margins);
  return {label:margin>=0?cls:0,margin,box,scores};
}
if(typeof module!=='undefined')module.exports=prismPredict;
