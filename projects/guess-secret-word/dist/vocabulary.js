(function(root){
// Only public vocabulary, search text, human submitted words and selection availability.
// No target, AI choice, embeddings, scores or rank data enter this panel.
function vocabularyRows(words,query='',submitted=[]){
 const used=new Set(submitted.map(w=>String(w).trim().toLowerCase())),needle=String(query).trim().toLowerCase();
 return [...words].sort().map(word=>({word,used:used.has(word),matches:word.includes(needle)}));
}
function createVocabularyPanel({words,search,list,count,status,select}){
 let submitted=[],enabled=true,reason='Choose a word, then lock your guess when ready.';
 const buttons=new Map([...words].sort().map(word=>{const button=document.createElement('button');button.type='button';button.className='vocabulary-word';button.dataset.word=word;button.onclick=()=>{if(enabled&&!button.disabled)select(word);};list.append(button);return [word,button];}));
 function render(){const rows=vocabularyRows(words,search.value,submitted);let matches=0;for(const row of rows){const b=buttons.get(row.word);b.hidden=!row.matches;b.disabled=!enabled||row.used;b.textContent=row.word+(row.used?' · used':'');b.setAttribute('aria-label',row.word+(row.used?' — already submitted':''));b.classList.toggle('used',row.used);if(row.matches)matches++;}count.textContent=words.length+' total · '+matches+' matching';status.textContent=matches?reason:'No matching words. Try another search.';}
 search.addEventListener('input',render);render();
 return {update({humanWords=[],canSelect=true,message=reason}={}){submitted=[...humanWords];enabled=canSelect;reason=message;render();}};
}
const api={vocabularyRows,createVocabularyPanel};if(typeof module!=='undefined')module.exports=api;else root.PublicVocabulary=api;
})(globalThis);
