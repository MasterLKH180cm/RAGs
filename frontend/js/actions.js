async function signIn(event){
  event.preventDefault();const input=$('#admin-token'),token=input.value.trim();input.value='';
  if(!token){txt('#login-error','請輸入具有管理員權限的權杖。');$('#login-error').hidden=false;return;}
  // A late bootstrap 401 belongs to the previous anonymous epoch. Abort it
  // before authenticating so it cannot clear a newer login or its result.
  showLogin();const epoch=state.epoch,controller=new AbortController();pending.add(controller);
  const submit=$('#login-submit');busy(submit,true,'驗證中…');$('#login-error').hidden=true;
  try{
    const res=await fetch('/admin/api/session',{method:'POST',headers:{Authorization:'Bearer '+token},
      credentials:'same-origin',cache:'no-store',signal:controller.signal});
    if(epoch!==state.epoch)return;
    if(!res.ok)throw new APIError(res.status);
    const info=await api('session');if(epoch!==state.epoch)return;
    showApp(info);notice('已安全登入。');
  }catch(e){
    if(epoch!==state.epoch)return;
    txt('#login-error',e.status===403?'需要管理員權限與安全連線。':
      '登入失敗，請確認權杖與身分驗證服務。');$('#login-error').hidden=false;
  }finally{pending.delete(controller);if(epoch===state.epoch)busy(submit,false,'安全登入 →');}
}
async function logout(){
  try{await api('session',{method:'DELETE'});}catch(_){}
  showLogin();notice('已登出工作區。');
}
async function addSource(event){
  event.preventDefault();const title=$('#add-title').value.trim(),content=$('#add-content').value.trim();
  if(!title||!content){notice('請填寫文件名稱及內容。',true);return;}
  const body={title,text:content,source:$('#add-source').value.trim()||'dashboard'};
  if($('#add-id').value.trim())body.document_id=$('#add-id').value.trim();
  const epoch=state.epoch,btn=$('#add-submit');busy(btn,true,'正在索引…');
  try{
    await api('documents',{method:'POST',body});
    if(epoch!==state.epoch)return;$('#add-dialog').close();$('#add-form').reset();
    notice('文件與索引已建立。');state.offset=0;await Promise.all([loadDocuments(),refreshOverview()]);
  }catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
  finally{if(epoch===state.epoch)busy(btn,false,'建立並索引');}
}
async function removeSource(event){
  event.preventDefault();const doc=state.deleteTarget;
  if(!doc||$('#delete-confirm').value.trim()!==doc.id)return;
  const epoch=state.epoch,btn=$('#delete-submit');busy(btn,true,'刪除中…');
  try{
    await api('documents/'+encodeURIComponent(doc.id),{method:'DELETE',headers:{'If-Match':doc.revision}});
    if(epoch!==state.epoch)return;
    state.deleteTarget=null;$('#delete-dialog').close();notice('文件已刪除。');
    await Promise.all([loadDocuments(),refreshOverview()]);
  }catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
  finally{if(epoch===state.epoch)busy(btn,false,'確認刪除');}
}
async function runQuery(event){
  event.preventDefault();const question=$('#query-question').value.trim();
  if(question.length<2){notice('問題至少需要兩個字元。',true);return;}
  const epoch=state.epoch,btn=$('#query-submit');busy(btn,true,'正在檢索…');txt('#query-status','執行中');
  try{
    const result=await api('query',{method:'POST',body:{question,mode:$('#query-mode').value,
      top_k:Number($('#query-topk').value),generate:$('#query-generate').checked}});
    if(epoch!==state.epoch)return;
    renderQuery(result);
    notice('檢索完成。');
  }catch(e){if(epoch===state.epoch){txt('#query-status','執行失敗');notice(errorText(e),true);}}
  finally{if(epoch===state.epoch)busy(btn,false,'開始檢索 ↗');}
}
