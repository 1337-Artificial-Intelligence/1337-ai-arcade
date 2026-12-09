const fs=require('node:fs'),assert=require('node:assert/strict'),f=require('../../dist/feedback.js');
const r=JSON.parse(fs.readFileSync('tests/friendly/friendly-evaluation.json','utf8'));assert.equal(r.at(-1).stage,'complete');let pending=[],audited=0;
for(const x of r){if(x.stage==='request'&&x.type==='guess')pending.push(x);if(x.stage==='trial'){
 assert.equal(pending.length,x.turns.length);assert.equal(new Set(x.turns.map(t=>t.ai.word)).size,x.turns.length);
 for(let i=0;i<x.turns.length;i++){
 const want=x.turns.slice(0,i).map(t=>Object.fromEntries(['human','ai'].map(p=>[p,t[p]?{word:t[p].word,...(x.mode==='friendly'?{range:f.range(t[p].rank)}:{rank:t[p].rank})}:null])));
 assert.deepEqual(pending[i].completed,want);
 assert.deepEqual(Object.keys(pending[i]).sort(),x.mode==='friendly'?['completed','mode','opening','stage','type']:['completed','mode','stage','type']);
 if(x.mode==='friendly'){assert.equal(pending[i].opening,x.opener);assert.ok(!JSON.stringify(pending[i]).includes('"rank"'));}
 audited++;
 }pending=[];
}}
assert.equal(pending.length,0);const median=a=>{a=[...a].sort((a,b)=>a-b);return(a[(a.length-1)>>1]+a[a.length>>1])/2;};
const groups=[];for(const mode of ['challenge','friendly'])for(const condition of ['solo','paired-random-human']){const rows=r.filter(x=>x.stage==='trial'&&x.mode===mode&&x.condition===condition),ms=rows.flatMap(x=>x.turns.map(t=>t.decisionMs));groups.push({mode,condition,matches:rows.length,aiWins:rows.filter(x=>x.outcome==='ai').length,draws:rows.filter(x=>x.outcome==='draw').length,humanWins:rows.filter(x=>x.outcome==='human').length,budgetReached:rows.filter(x=>x.outcome==='budget').length,failures:rows.filter(x=>x.failure),medianRounds:median(rows.map(x=>x.rounds)),maxRounds:Math.max(...rows.map(x=>x.rounds)),roundDistribution:Object.fromEntries([...new Set(rows.map(x=>x.rounds))].sort().map(n=>[n,rows.filter(x=>x.rounds===n).length])),solvedByTwo:rows.filter(x=>['ai','draw'].includes(x.outcome)&&x.rounds<=2).length,solvedExactlyTwo:rows.filter(x=>['ai','draw'].includes(x.outcome)&&x.rounds===2).length,medianDecisionMs:median(ms),maxDecisionMs:Math.max(...ms),duplicates:rows.filter(x=>new Set(x.turns.map(t=>t.ai.word)).size!==x.turns.length).length,invalid:rows.flatMap(x=>x.turns).filter(t=>!/^[a-z]+$/.test(t.ai.word)).length});}
const protocol=r.find(x=>x.stage==='protocol');for(const target of protocol.targets)for(const condition of protocol.conditions){const rows=r.filter(x=>x.stage==='trial'&&x.mode==='friendly'&&x.target===target&&x.condition===condition);assert.deepEqual(rows.map(x=>x.opener),protocol.openers);assert.deepEqual(rows.map(x=>x.turns[0].ai.word),protocol.openers);}
process.stdout.write(JSON.stringify({audit:{passed:true,decisionPayloads:audited,friendlyExactRankKeys:0,openingScheduleIdenticalAcrossTargets:true,noDerivedClueOrdering:true},protocol,groups},null,2)+'\n');
