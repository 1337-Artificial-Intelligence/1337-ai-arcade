const fs=require('node:fs'),assert=require('node:assert/strict');const {REFERENCE}=require('../../dist/data.js');
const rows=JSON.parse(fs.readFileSync('tests/search-prototype/search-evaluation.json','utf8'));assert.equal(rows.at(-1).stage,'complete');
const pub=rows.find(r=>r.stage==='public data');assert.deepEqual(pub.words,REFERENCE);assert.equal(pub.vectorCount,296);assert.equal(pub.dimensions,384);
let pending=[],audited=0,loads=0;
for(const r of rows){
 if(r.stage==='request'){
  if(r.type==='load'){loads++;assert.deepEqual([...r.keys].sort(),['vectors','version','words']);assert.deepEqual(r.words,REFERENCE);assert.equal(r.vectorCount,296);assert.equal(r.dimensions,384);}
  else{assert.deepEqual(Object.keys(r).sort(),['completed','stage','type']);pending.push(r);}
 }else if(r.stage==='trial'||r.stage==='coverage'){
  assert.equal(r.officialScoreCalls,r.turns.length);assert.equal(new Set(r.turns.map(t=>t.word)).size,r.turns.length);assert.ok(r.turns.every(t=>REFERENCE.includes(t.word)));assert.ok(r.turns.length<=10);assert.equal(r.win,r.turns.at(-1)?.word===r.target);
  if(r.agent==='search'){const decisions=r.turns.filter(t=>!t.controlledOpener);assert.equal(pending.length,decisions.length);decisions.forEach((t,j)=>{assert.deepEqual(pending[j].completed,r.turns.slice(0,t.turn-1).map(x=>({human:null,ai:{word:x.word,rank:x.rank}})));audited++;});pending=[];}
 }else if(r.stage==='feedback probe'){assert.deepEqual(pending.map(p=>p.completed),[r.a,r.b].map(h=>h.map(x=>({human:null,ai:x.ai}))));audited+=2;pending=[];}
}
assert.equal(loads,1);assert.equal(pending.length,0);
const med=a=>{a=[...a].sort((a,b)=>a-b);return a.length?(a[(a.length-1)>>1]+a[a.length>>1])/2:null;};
function stats(rs){const turns=rs.flatMap(r=>r.turns).filter(t=>!t.controlledOpener),loss=rs.filter(r=>!r.win);return {matches:rs.length,wins:rs.filter(r=>r.win).length,winningGuessCounts:rs.filter(r=>r.win).map(r=>r.guesses),guessDistribution:Object.fromEntries([...new Set(rs.map(r=>r.guesses))].sort((a,b)=>a-b).map(n=>[n,rs.filter(r=>r.guesses===n).length])),failures:rs.filter(r=>r.failure).map(r=>r.failure),duplicates:rs.reduce((n,r)=>n+r.turns.length-new Set(r.turns.map(t=>t.word)).size,0),invalid:rs.flatMap(r=>r.turns).filter(t=>!REFERENCE.includes(t.word)).length,decisionCount:turns.length,medianDecisionMs:med(turns.map(t=>t.decisionMs)),slowestDecisionMs:Math.max(...turns.map(t=>t.decisionMs)),unsuccessfulBestRanks:loss.map(r=>r.bestRank),unsuccessfulMedianBestRank:med(loss.map(r=>r.bestRank)),unsuccessfulBestRankRange:loss.length?[Math.min(...loss.map(r=>r.bestRank)),Math.max(...loss.map(r=>r.bestRank))]:null};}
const search=rows.filter(r=>r.stage==='trial'&&r.agent==='search'),random=rows.filter(r=>r.stage==='trial'&&r.agent==='random'),coverage=rows.filter(r=>r.stage==='coverage');
const summary={audit:{passed:true,loadRequests:loads,guessRequests:audited,publicVocabularyCount:296,publicVectorDimensions:384,perGuessKeys:['type','completed'],noScoringCapabilityInWorker:true},scorerLoad:rows.find(r=>r.stage==='scorer load'),searchSetup:rows.find(r=>r.stage==='search load'),search:stats(search),random:stats(random),coverage:stats(coverage),feedbackProbe:rows.find(r=>r.stage==='feedback probe'),perTarget:[...new Set(search.map(r=>r.target))].map(target=>({target,search:search.filter(r=>r.target===target).map(r=>({opener:r.opener,guesses:r.guesses,win:r.win})),randomWins:random.filter(r=>r.target===target&&r.win).length,randomUnsuccessfulMedianBestRank:med(random.filter(r=>r.target===target&&!r.win).map(r=>r.bestRank))})),qualified:search.length===30&&coverage.length===296&&[...search,...coverage].every(r=>r.win&&!r.failure)};
process.stdout.write(JSON.stringify(summary,null,2)+'\n');
