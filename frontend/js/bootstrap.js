async function bootstrap(){
  const epoch=state.epoch;
  try{const info=await api('session');if(epoch===state.epoch)showApp(info);}
  catch(_){if(epoch===state.epoch)showLogin();}
}
function init(){
  try{const p=localStorage.getItem('rags-admin-theme');
    if(p==='dark'||p==='light')document.body.dataset.theme=p;}catch(_){}
  $('#theme-toggle').addEventListener('click',()=>{
    const mode=document.body.dataset.theme==='dark'?'light':'dark';
    document.body.dataset.theme=mode;
    try{localStorage.setItem('rags-admin-theme',mode);}catch(_){}
  });
  $('#login-form').addEventListener('submit',signIn);
  $('#logout-button').addEventListener('click',logout);
  $('#show-token').addEventListener('click',()=>{
    const input=$('#admin-token'),shown=input.type==='password';
    input.type=shown?'text':'password';$('#show-token').textContent=shown?'隱藏':'顯示';
    $('#show-token').setAttribute('aria-pressed',String(shown));
  });
  $$('.nav-item').forEach(b=>b.addEventListener('click',()=>changeView(b.dataset.view)));
  $$('[data-go]').forEach(b=>b.addEventListener('click',()=>changeView(b.dataset.go)));
  $('#refresh-button').addEventListener('click',()=>{
    if(state.view==='documents')loadDocuments();
    else if(state.view==='settings')loadOperations();else refreshOverview();
  });
  $('#menu-toggle').addEventListener('click',()=>{
    const open=!$('#sidebar').classList.contains('open');
    $('#sidebar').classList.toggle('open',open);$('#nav-scrim').hidden=!open;
    $('#menu-toggle').setAttribute('aria-expanded',String(open));
  });
  $('#mobile-close').addEventListener('click',closeMenu);
  $('#nav-scrim').addEventListener('click',closeMenu);
  document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMenu();});
  $$('[data-open-add]').forEach(b=>b.addEventListener('click',()=>{
    $('#add-dialog').showModal();$('#add-title').focus();
  }));
  $$('[data-close-dialog]').forEach(b=>b.addEventListener('click',()=>{
    $('#'+b.dataset.closeDialog).close();
  }));
  $('#add-form').addEventListener('submit',addSource);
  $('#delete-form').addEventListener('submit',removeSource);
  $('#query-form').addEventListener('submit',runQuery);
  $('#agent-form').addEventListener('submit',startAgent);
  $('#agent-approve').addEventListener('click',()=>decideAgent(true));
  $('#agent-deny').addEventListener('click',()=>decideAgent(false));
  $('#workflow-form').addEventListener('submit',startWorkflow);
  $('#workflow-approve').addEventListener('click',()=>decideWorkflow(true));
  $('#workflow-deny').addEventListener('click',()=>decideWorkflow(false));
  $('#workflow-recover').addEventListener('click',recoverWorkflow);
  $('#workflow-template').addEventListener('change',()=>{
    const template=state.workflowTemplates.find(t=>t.name===$('#workflow-template').value);
    txt('#workflow-description',template?.description||'—');
    renderWorkflowGraph(template,null);
  });
  $('#delete-confirm').addEventListener('input',()=>{
    $('#delete-submit').disabled=!state.deleteTarget||
      $('#delete-confirm').value.trim()!==state.deleteTarget.id;
  });
  $('#document-search').addEventListener('input',e=>{
    clearTimeout(searchTimer);const value=e.target.value.trim();
    searchTimer=setTimeout(()=>{state.search=value;state.offset=0;loadDocuments();},280);
  });
  $('#page-prev').addEventListener('click',()=>{
    state.offset=Math.max(0,state.offset-state.limit);loadDocuments();
  });
  $('#page-next').addEventListener('click',()=>{
    state.offset+=state.limit;loadDocuments();
  });
  setInterval(()=>{
    if(state.authenticated&&(state.view==='overview'||state.view==='observability')
      &&!document.hidden)refreshOverview();
  },30000);
  bootstrap();
}
init();
