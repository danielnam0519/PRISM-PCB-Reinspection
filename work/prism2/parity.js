const fs=require("node:fs"),path=require("node:path");
const predict=require("./inference.js");
const qa=JSON.parse(fs.readFileSync(path.join(__dirname,"parity.json")));
const w={};
for(const [k,encoded] of Object.entries(qa.w)){
  const bytes=Uint8Array.from(Buffer.from(encoded,"base64"));w[k]=new Float32Array(bytes.buffer);
}
let agreement=0,maxScoreDiff=0,maxBoxDiff=0;
for(const c of qa.cases){
  const v=predict(Buffer.from(c.pixels,"base64"),w);
  agreement+=Number(v.label===c.label);
  maxScoreDiff=Math.max(maxScoreDiff,...v.scores.map((x,i)=>Math.abs(x-c.scores[i])));
  if(v.label>0&&v.label===c.label)maxBoxDiff=Math.max(maxBoxDiff,...v.box.map((x,i)=>Math.abs(x-c.boxes[v.label-1][i])));
}
console.log({agreement,n:qa.cases.length,maxScoreDiff,maxBoxDiff});
if(agreement!==qa.cases.length||maxBoxDiff>0.5||maxScoreDiff>0.05)process.exitCode=1;
