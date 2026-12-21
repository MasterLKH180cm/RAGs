function renderDocuments(data){
  const root=$('#documents-body');root.replaceChildren();
  txt('#document-count','共 '+n(data.total)+' 份文件');
  if(!data.items.length){
    const tr=el('tr'),td=el('td','empty-state',state.search?
      '沒有符合搜尋條件的文件。':'目前沒有任何文件，可以新增第一份來源。');
    td.colSpan=4;tr.append(td);root.append(tr);
  }
  data.items.forEach(doc=>{
    const tr=el('tr'),name=el('td');
    name.append(el('strong','doc-title',doc.title),el('span','doc-id',doc.id));
    const source=el('td');source.append(el('span','source-tag',doc.source));
    const updated=el('td','',date(doc.updated_at));
    const actions=el('td','right'),remove=el('button','row-button danger','刪除');
    remove.type='button';remove.setAttribute('aria-label','刪除 '+doc.title);
    remove.addEventListener('click',()=>openDelete(doc));actions.append(remove);
    tr.append(name,source,updated,actions);root.append(tr);
  });
  const start=data.total?data.offset+1:0,end=Math.min(data.total,data.offset+data.items.length);
  txt('#document-range','顯示 '+start+'–'+end+' / '+n(data.total));
  $('#page-prev').disabled=state.offset===0;
  $('#page-next').disabled=state.offset+state.limit>=data.total;
}
async function loadDocuments(){
  const epoch=state.epoch,request=++documentsRequest,root=$('#documents-body');root.replaceChildren();
  const tr=el('tr'),td=el('td','empty-state','正在讀取文件…');td.colSpan=4;tr.append(td);root.append(tr);
  const qs=new URLSearchParams({search:state.search,offset:String(state.offset),limit:String(state.limit)});
  try{
    const data=await api('documents?'+qs.toString());
    if(epoch===state.epoch&&request===documentsRequest)renderDocuments(data);
  }catch(e){
    if(epoch===state.epoch&&request===documentsRequest){td.textContent=errorText(e);root.replaceChildren(tr);}
  }
}
function openDelete(doc){
  state.deleteTarget=doc;txt('#delete-target',doc.id);$('#delete-confirm').value='';
  $('#delete-submit').disabled=true;$('#delete-dialog').showModal();$('#delete-confirm').focus();
}
async function loadOperations(){
  const epoch=state.epoch;
  try{
    const d=await api('operations');
    if(epoch!==state.epoch)return;
    txt('#setting-auth',d.auth_mode);txt('#setting-storage',d.storage);
    txt('#setting-embedding',d.embedding_provider);
    txt('#setting-generation',d.generation_provider);
    const modelSelect=$('#model-preset'),tokenizerSelect=$('#tokenizer-preset');
    if(modelSelect&&tokenizerSelect){
      const choices=d.model_selection||{embeddings:[],tokenizers:[]};
      modelSelect.replaceChildren();tokenizerSelect.replaceChildren();
      (choices.embeddings||[]).forEach(item=>{
        const option=el('option','',item.label+' · '+item.provider+(item.enabled===false?'（功能停用）':''));
        option.value=item.id;modelSelect.append(option);
      });
      (choices.tokenizers||[]).forEach(item=>{
        const option=el('option','',item.label+(item.enabled===false?'（功能停用）':''));
        option.value=item.id;tokenizerSelect.append(option);
      });
      const preview=()=>{
        const model=(choices.embeddings||[]).find(item=>item.id===modelSelect.value);
        const tokenizer=(choices.tokenizers||[]).find(item=>item.id===tokenizerSelect.value);
        txt('#model-preset-description',model?model.description:'');
        txt('#tokenizer-preset-description',tokenizer?tokenizer.description:'');
        // Only fixed catalog IDs form commands; never interpolate model text,
        // endpoints, credentials, paths or user-controlled descriptions.
        const safe=value=>/^[a-z0-9][a-z0-9-]{0,63}$/.test(value);
        const command=$('#model-config-command');
        if(!command)return;
        if(!model||!tokenizer||!safe(model.id)||!safe(tokenizer.id)){command.value='';return;}
        const artifact=['huggingface','sentencepiece'].includes(tokenizer.backend)
          ?' --tokenizer-path /absolute/path/to/'+(tokenizer.backend==='huggingface'?'tokenizer.json':'tokenizer.model'):'';
        command.value='rags configure --embedding '+model.id+' --tokenizer '+tokenizer.id+artifact+' --output rags.models.env';
      };
      modelSelect.onchange=preview;tokenizerSelect.onchange=preview;preview();
    }
    const perms=$('#permission-list');perms.replaceChildren();
    (d.permissions||[]).forEach(p=>perms.append(el('span','scope-chip',p)));
    const flags=$('#feature-list');flags.replaceChildren();
    Object.entries(d.features||{}).sort((a,b)=>a[0].localeCompare(b[0])).forEach(pair=>{
      const item=el('div','feature-item');
      item.append(el('span','',pair[0]),el('span',pair[1]?'feature-state':'feature-state disabled',pair[1]?'已啟用':'停用'));
      flags.append(item);
    });
  }catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
}
function renderQuery(result){
  $('#query-empty').hidden=true;$('#query-output').hidden=false;
  const answer=result.answer||(result.outcome==='insufficient_evidence'
    ?'目前沒有足夠的授權證據回答此問題。'
    :'已完成檢索；未開啟模型回答，請查閱來源證據。');
  txt('#query-answer',answer);
  txt('#query-status',result.outcome==='insufficient_evidence'?'證據不足':'完成');
  const cites=Array.isArray(result.citations)?result.citations:[];
  txt('#citation-count',cites.length+' 份證據');
  const root=$('#query-citations');root.replaceChildren();
  if(!cites.length)root.append(el('p','empty-state','沒有可引用的來源。'));
  cites.forEach(c=>{
    const card=el('article','citation-card'),head=el('div','citation-title');
    head.append(el('span','',c.title||c.document_id||'來源文件'));
    if(Number.isFinite(c.score))head.append(el('span','citation-score','Score '+c.score.toFixed(3)));
    card.append(head,el('p','citation-meta',[c.source,c.section].filter(Boolean).join(' · ')));
    // The answer references exact [chunk_id] values. Expose the same ID on
    // each evidence card so citations remain auditable even with duplicate titles.
    if(typeof c.chunk_id==='string'&&c.chunk_id){
      const reference=el('div','citation-reference');
      reference.append(el('span','citation-reference-label','引用 ID'),
        el('code','citation-id','['+c.chunk_id+']'));
      card.append(reference);
    }
    card.append(el('div','citation-text',c.text||'沒有可顯示的摘錄。'));root.append(card);
  });
}
