(function(root){
// No scorer, target collection, target vector, evaluator callback or secret-specific table.
// Each row is a hypothetical world derived only from the complete public vocabulary.
class PublicSearch {
 constructor({words,vectors,mode='challenge'}){
  if(!Array.isArray(words)||new Set(words).size!==words.length||!words.length||words.some(w=>!/^[a-z]+$/.test(w)))throw Error('Invalid public vocabulary');
  const dim=vectors?.[0]?.length;if(!dim||vectors.length!==words.length||vectors.some(v=>v.length!==dim||!v.every(Number.isFinite)))throw Error('Invalid public embeddings');
  this.mode=mode;this.words=[...words];this.index=new Map(words.map((w,i)=>[w,i]));const n=words.length;this.ranks=Array.from({length:n},()=>new Uint16Array(n));
  const cosine=(a,b)=>Math.max(-1,Math.min(1,a.reduce((s,x,i)=>s+x*b[i],0)/Math.sqrt(a.reduce((s,x)=>s+x*x,0)*b.reduce((s,x)=>s+x*x,0))));
  for(let h=0;h<n;h++){
   const order=words.map((word,i)=>({word,i,score:cosine(vectors[h],vectors[i])})).filter(r=>r.i!==h).sort((a,b)=>b.score-a.score||(a.word<b.word?-1:a.word>b.word?1:0));
   this.ranks[h][h]=1;order.forEach((r,i)=>this.ranks[h][r.i]=i+2);
  }
 }
 choose(completed,opening){
  const band=r=>r===1?'1':r<=10?'2-10':r<=30?'11-30':r<=80?'31-80':'81+';
  const friendly=this.mode==='friendly';
  if(friendly&&!completed.length&&this.index.has(opening))return {word:opening,hypotheses:this.words.length,ignoredClues:0};
  const used=new Set(),clues=[];let ignored=0;
  for(const row of completed){
   for(const player of ['human','ai']){const g=row[player];if(!g)continue;if(typeof g.word!=='string'||(friendly?('rank' in g||!['1','2-10','11-30','31-80','81+'].includes(g.range)):(!Number.isInteger(g.rank)||g.rank<1)))throw Error('Invalid completed public feedback');
    if(player==='ai')used.add(g.word);
    const i=this.index.get(g.word);if(i===undefined){ignored++;continue;}clues.push({i,value:friendly?g.range:g.rank});
   }
  }
  const hypotheses=this.words.map((_,i)=>i).filter(h=>!used.has(this.words[h])&&clues.every(c=>(friendly?band(this.ranks[h][c.i]):this.ranks[h][c.i])===c.value));
  if(!hypotheses.length)throw Error('Completed feedback is inconsistent with the public word model. Reload the local model and retry.');
  let best=null;
  for(let g=0;g<this.words.length;g++){
   if(used.has(this.words[g]))continue;
   // Expected unresolved hypotheses under a uniform surviving-public-word prior.
   // Rank 1 ends the match, so that branch has zero remaining search cost.
   const counts=new Map();for(const h of hypotheses){const rank=friendly?band(this.ranks[h][g]):this.ranks[h][g];if(rank!==1&&rank!=='1')counts.set(rank,(counts.get(rank)||0)+1);}
   const cost=[...counts.values()].reduce((s,n)=>s+n*n,0),possible=hypotheses.includes(g);
   if(!best||cost<best.cost||cost===best.cost&&(possible&&!best.possible||possible===best.possible&&this.words[g]<best.word))best={word:this.words[g],cost,possible};
  }
  if(!best)throw Error('No unused public words remain');
  return {word:best.word,hypotheses:hypotheses.length,ignoredClues:ignored};
 }
}
if(typeof module!=='undefined')module.exports={PublicSearch};else root.PublicSearch=PublicSearch;
})(globalThis);
