(function(root){
const range=rank=>rank===1?'1':rank<=10?'2-10':rank<=30?'11-30':rank<=80?'31-80':'81+';
const display=g=>g.range?'#'+g.range.replaceAll('-','–'):'#'+g.rank;
const describe=g=>g.range?({'1':'Exact match','2-10':'Very close','11-30':'Close','31-80':'Getting warmer','81+':'Keep exploring'}[g.range]):root.WordRank.label(g.rank);
root.GameFeedback={range,display,describe};
if(typeof module!=='undefined')module.exports=root.GameFeedback;
})(globalThis);
