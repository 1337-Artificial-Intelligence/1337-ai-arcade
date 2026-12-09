(function(root){
  const cosine=(a,b)=>Math.max(-1,Math.min(1,a.reduce((s,x,i)=>s+x*b[i],0)/Math.sqrt(a.reduce((s,x)=>s+x*x,0)*b.reduce((s,x)=>s+x*x,0))));
  function rankGuess(target,word,score,referenceScores) {
    if(word===target)return 1;
    if(!Number.isFinite(score))throw Error('Invalid similarity');
    // Insert into the full non-target reference order; #1 is reserved for exact identity.
    // Ties use alphabetical order. An outside word can finish at N+1.
    return 2+referenceScores.filter(r=>r.word!==target&&(r.score>score||(r.score===score&&r.word<word))).length;
  }
  const label=rank=>rank===1?'Exact match':rank<=10?'Very close':rank<=30?'Close':rank<=80?'Getting warmer':'Keep exploring';
  const api={cosine,rankGuess,label};
  if(typeof module!=='undefined')module.exports=api;else root.WordRank=api;
})(globalThis);
