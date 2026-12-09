const fs=require('node:fs'),assert=require('node:assert/strict');
const input=process.argv[2]||'tests/model-evaluation/bounded-llama-comparison.json';
const records=JSON.parse(fs.readFileSync(input,'utf8'));
assert.equal(records.at(-1).stage,'comparison complete','Refuse an incomplete export');
const policy=require('../../dist/ai-policy.js');
const protocol=records.find(r=>r.stage==='protocol');
function median(a){a=[...a].sort((a,b)=>a-b);return a.length?(a[(a.length-1)>>1]+a[a.length>>1])/2:null;}
const summary={source:input,kind:'Real local Llama comparison; excludes simulated UI results',protocol,models:[]};
for(const registry of records.filter(r=>r.stage==='registry')){
 const model=registry.model,rows=records.filter(r=>r.model===model),attempts=rows.filter(r=>r.stage==='attempt'),accepted=rows.filter(r=>r.stage==='accepted'),matches=rows.filter(r=>r.stage==='match result');
 let audited=0;
 for(const target of protocol.targets){
  const completed=[];let rejected=[];
  for(const row of rows.filter(r=>r.target===target)){
   if(row.stage==='attempt'){
    const publicRequest=JSON.parse(row.messages[1].content);
    assert.deepEqual(publicRequest.completedRounds,completed);
    assert.deepEqual(publicRequest.doNotRepeat,completed.map(r=>r.ai.word));
    assert.deepEqual(Object.keys(publicRequest).sort(),['bestPublicClues','completedRounds','doNotRepeat','instruction','rejectedOutputs']);
    assert.deepEqual(row.generation,protocol.generation);
    const repairs=rejected.map(r=>({raw:r.raw.slice(0,100),reason:r.error,code:r.code,word:r.code==='duplicate'?policy.parseWord(r.raw):null}));
    assert.deepEqual(publicRequest.rejectedOutputs,repairs);
    assert.deepEqual(row.messages,policy.messages(completed,repairs));
    assert.ok(row.attempt>=1&&row.attempt<=3);
    if(rejected.length){assert.equal(row.messages.at(-2).content,rejected.at(-1).raw);assert.match(row.messages.at(-1).content,/Rejected:/);}
    if(!row.valid)rejected.push(row);audited++;
   }else if(row.stage==='accepted'){
    assert.equal(attempts.filter(r=>r.target===target&&r.turn===row.turn&&r.valid).length,1);
    completed.push({round:completed.length+1,human:null,ai:{word:row.word,rank:row.rank}});rejected=[];
   }
  }
 }
 const duplicates=attempts.filter(r=>r.code==='duplicate').length,invalid=attempts.filter(r=>r.code==='invalid-format').length;
 const first=rows.find(r=>r.stage==='first load'),cached=rows.find(r=>r.stage==='cached load');
 summary.models.push({model,registryVramEstimateMB:registry.record?.vram_required_MB,initialization:first?{ms:first.ms,cacheEntriesBefore:first.cacheEntriesBefore,cacheEntriesAfter:first.cacheEntriesAfter,coldModelCache:first.cacheEntriesBefore===0,finalProgress:first.progress.at(-1)?.text}:null,cachedNewWorkerMs:cached?.ms??null,loadFailures:rows.filter(r=>r.stage==='load failure'),engineFailures:rows.filter(r=>r.stage==='model failure'||r.stage==='turn failure'&&!r.error.includes('three times')),rawGenerations:attempts.length,accepted:accepted.length,duplicateRejections:duplicates,duplicateRate:attempts.length?duplicates/attempts.length:null,invalidRejections:invalid,invalidRate:attempts.length?invalid/attempts.length:null,acceptedQuoted:attempts.filter(r=>r.valid&&r.format==='quoted').length,acceptedSingleLetters:accepted.filter(r=>r.word.length===1).map(r=>({target:r.target,word:r.word,rank:r.rank})),medianAcceptedTurnMs:median(accepted.map(r=>r.ms)),slowestAcceptedTurnMs:accepted.length?Math.max(...accepted.map(r=>r.ms)):null,matchesCompleted:matches.filter(r=>r.outcome!=='failure').length,matchesAttempted:matches.length,validationExhaustions:matches.filter(r=>r.outcome==='failure'&&r.failure?.includes('three times')).length,wins:matches.filter(r=>r.outcome==='win').length,targets:matches.map(r=>({target:r.target,outcome:r.outcome,accepted:r.accepted,bestRank:r.bestRank,bestWords:r.completed.filter(c=>c.ai.rank===r.bestRank).map(c=>c.ai.word),guesses:r.completed.map(c=>c.ai.word)})),auditedRequests:audited,qualified:matches.length===5&&matches.every(r=>r.outcome!=='failure')&&matches.filter(r=>r.outcome==='win').length>=3});
}
summary.limitations=['One fixed seed, one desktop GPU/browser, no simultaneous human opponent; five targets only.','A-Z validation is not an English dictionary; single letters and invented words may be accepted and are reported separately.','Loading progress MB are runtime-reported parameter volumes, not HTTP wire bytes. Cached loading means a new worker on the same page.'];
process.stdout.write(JSON.stringify(summary,null,2)+'\n');
