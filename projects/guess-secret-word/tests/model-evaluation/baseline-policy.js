(function(root){
const MODEL='Llama-3.2-1B-Instruct-q4f32_1-MLC';
const LIBRARY='https://esm.run/@mlc-ai/web-llm@0.2.80';
function parseWord(raw,ownHistory=[]){
  if(typeof raw!=='string')throw Error('AI returned no text');
  const word=raw.trim().toLowerCase();
  if(!/^[a-z]{1,48}$/.test(word))throw Error('AI must return exactly one English word using A–Z');
  if(ownHistory.includes(word))throw Error('AI repeated its own earlier guess');
  return word;
}
function publicHistory(completed){return completed.map((r,i)=>({round:i+1,human:r.human?{word:r.human.word,rank:r.human.rank}:null,ai:{word:r.ai.word,rank:r.ai.rank}}));}
function messages(completed,rejected=[]){
  const history=publicHistory(completed);
  const ranked=history.flatMap(r=>[r.human,r.ai]).filter(Boolean).sort((a,b)=>a.rank-b.rank).slice(0,12);
  // Long games retain recent context and the best public clues. Own-history validation
  // still checks the full history outside the model, with bounded repairs.
  return [{role:'system',content:'You are the AI player in Guess the Secret Word, a simultaneous word game. Discover one hidden familiar English word from semantic closeness ranks. Lower ranks mean closer meaning in a fixed 296-word reference; only the exact answer earns #1. Ranks are not probabilities. You do not know the answer or possible target list. You see only completed rounds. Choose ONE new English word per turn. Use the lowest-rank previous clues to explore related meanings; move away from high-rank clues. Do not repeat your own previous words. You may guess a word the human previously used. Return ONLY one plain word made of letters A-Z. No explanation, punctuation, quotes or alternatives.'},
  {role:'user',content:JSON.stringify({completedRounds:history.slice(-12),bestPublicClues:ranked,doNotRepeat:history.slice(-30).map(r=>r.ai.word),rejectedOutputs:rejected.slice(-3),instruction:history.length?'Choose your next word using the ranks above.':'No clues yet. Choose an opening word to explore.'})}];
}
const api={MODEL,LIBRARY,parseWord,publicHistory,messages};
if(typeof module!=='undefined')module.exports=api;else root.AIPolicy=api;
})(globalThis);
