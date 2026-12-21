const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const titles = {overview:'總覽',documents:'知識文件',explorer:'檢索探索',agents:'自主代理',observability:'可觀測性',settings:'設定與權限'};
const state = {csrf:'',tenant:'',permissions:[],view:'overview',offset:0,search:'',limit:20,deleteTarget:null,agentRun:null,workflowRun:null,workflowTemplates:[],loading:false,authenticated:false,epoch:0};
const pending=new Set();
let searchTimer,toastTimer;
let documentsRequest=0;
function el(tag,klass,label){
  const item=document.createElement(tag); if(klass)item.className=klass;
  if(label!==undefined&&label!==null)item.textContent=String(label);return item;
}
function txt(id,value){$(id).textContent=value===null||value===undefined?'—':String(value);}
function n(value){return Number.isFinite(value)?new Intl.NumberFormat('zh-TW').format(value):'—';}
function date(value){const d=new Date(value);return Number.isFinite(d.getTime())
  ?new Intl.DateTimeFormat('zh-TW',{dateStyle:'medium',timeStyle:'short'}).format(d):'—';}
function ms(value){return Number.isFinite(value)?value.toFixed(1)+' ms':'—';}
function notice(message,isError=false){
  if(!message)return;
  const node=$('#global-notice');node.textContent=message;node.classList.toggle('error',isError);
  node.classList.add('visible');clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>node.classList.remove('visible'),4200);
}
function resetTenantUI(){
  // Clear ALL tenant content before revealing a different identity. Abort
  // requests in flight and ensure late responses cannot repopulate the DOM.
  state.epoch+=1;
  for(const controller of pending)controller.abort();
  pending.clear();
  state.csrf='';state.tenant='';state.permissions=[];state.offset=0;
  state.search='';state.loading=false;state.deleteTarget=null;state.agentRun=null;
  state.workflowRun=null;state.workflowTemplates=[];
  clearTimeout(searchTimer);
  for(const id of ['#query-citations','#documents-body',
      '#activity-list','#feature-list','#permission-list','#overview-chart','#monitor-chart']){
    $(id).replaceChildren();
  }
  $('#query-output').hidden=true;$('#query-empty').hidden=false;
  $('#agent-output').hidden=true;$('#agent-empty').hidden=false;
  $('#agent-approval').hidden=true;
  $('#workflow-actions').hidden=true;$('#workflow-approval').hidden=true;
  $('#workflow-recover').hidden=true;$('#workflow-graph').replaceChildren();
  $('#login-error').hidden=true;$('#login-error').textContent='';
  $('#query-form').reset();$('#add-form').reset();$('#delete-form').reset();$('#agent-form').reset();$('#workflow-form').reset();
  $('#document-search').value='';$('#delete-confirm').value='';
  $('#delete-submit').disabled=true;
  // Async request finalizers skip a changed identity by design; restore all
  // tenant-specific controls here instead of leaving them busy for the next login.
  $('#query-submit').disabled=false;$('#query-submit').textContent='開始檢索 ↗';
  $('#add-submit').disabled=false;$('#add-submit').textContent='建立並索引';
  $('#agent-submit').disabled=false;$('#agent-submit').textContent='執行代理任務 ↗';
  $('#agent-approve').disabled=false;$('#agent-deny').disabled=false;
  $('#workflow-start').disabled=false;$('#workflow-start').textContent='執行工作流 →';
  $('#workflow-approve').disabled=false;$('#workflow-deny').disabled=false;
  $('#login-submit').disabled=false;$('#login-submit').textContent='安全登入 →';
  for(const id of ['#add-dialog','#delete-dialog'])if($(id).open)$(id).close();
  for(const id of ['#query-answer','#citation-count','#query-status',
      '#document-count','#document-range','#stat-documents','#stat-chunks',
      '#stat-revisions','#stat-images','#setting-tenant','#setting-auth',
      '#setting-storage','#setting-embedding','#setting-generation',
      '#tenant-sidebar','#session-expiry','#agent-answer','#agent-run-id',
      '#agent-steps','#agent-tool-count','#agent-stop-reason','#agent-pending-tool',
      '#agent-pending-args','#agent-status','#agent-availability',
      '#workflow-status','#workflow-availability','#workflow-cursor','#workflow-run-id',
      '#workflow-human-status','#workflow-sources','#workflow-description','#monitor-requests',
      '#monitor-errors','#monitor-p50','#monitor-p95','#exported-spans',
      '#dropped-spans','#failed-exports','#collector-status'])txt(id,'—');
  $('#global-notice').classList.remove('visible');
}
function showLogin(){
  resetTenantUI();state.authenticated=false;
  $('#workspace').hidden=true;$('#auth-screen').hidden=false;$('#admin-token').value='';
}
function showApp(info){
  resetTenantUI();state.authenticated=true;
  state.integrated=info.platform_mode==='integrated';
  $$('.nav-item').forEach(button=>{
    if(button.dataset.view==='agents')button.hidden=state.integrated;
  });
  state.csrf=info.csrf;state.tenant=info.tenant;state.permissions=info.permissions||[];
  txt('#tenant-sidebar',info.tenant);txt('#setting-tenant',info.tenant);
  txt('#session-expiry','有效至 '+date(info.expires_at));
  $('#auth-screen').hidden=true;$('#workspace').hidden=false;changeView('overview');
}
class APIError extends Error{constructor(status,code){super(code||'request_failed');this.status=status;}}
class StaleSession extends Error{constructor(){super('stale_session');}}
async function api(path,{method='GET',body,headers={}}={}){
  const epoch=state.epoch,controller=new AbortController();
  pending.add(controller);
  const h={Accept:'application/json',...headers};if(method!=='GET')h['X-CSRF-Token']=state.csrf;
  if(body!==undefined){body=JSON.stringify(body);h['Content-Type']='application/json';}
  try{
    const response=await fetch('/admin/api/'+path,{method,headers:h,body,credentials:'same-origin',
      cache:'no-store',signal:controller.signal});
    if(epoch!==state.epoch)throw new StaleSession();
    if(!response.ok){
      let code='request_failed';
      try{code=(await response.json()).detail?.code||code;}catch(_){}
      if(epoch!==state.epoch)throw new StaleSession();
      if(response.status===401)showLogin();
      throw new APIError(response.status,code);
    }
    if(response.status===204)return null;
    const data=await response.json();
    if(epoch!==state.epoch)throw new StaleSession();
    return data;
  }catch(error){
    if(epoch!==state.epoch||error.name==='AbortError')throw new StaleSession();
    if(error instanceof APIError||error instanceof StaleSession)throw error;
    throw new Error('network_error');
  }finally{pending.delete(controller);}
}
function errorText(error){
  if(error instanceof StaleSession)return '';
  if(!(error instanceof APIError))return '連線暫時中斷，請稍後再試。';
  if(error.status===401)return '工作階段已到期，請重新登入。';
  if(error.status===403)return '權限不足或操作驗證失敗。';
  if(error.status===409)return '文件已更新，請重新整理後重試。';
  if(error.status===422)return '輸入資料有誤，請檢查格式。';
  if(error.status===503)return '後端或身分驗證服務暫時不可用。';
  return '操作未完成，請稍後重試。';
}
function busy(button,enabled,label){
  button.disabled=enabled;if(label!==undefined)button.textContent=label;
}
function closeMenu(){
  $('#sidebar').classList.remove('open');$('#nav-scrim').hidden=true;
  $('#menu-toggle').setAttribute('aria-expanded','false');
}
function changeView(view){
  if(view==='agents'&&state.integrated)return;
  if(!(view in titles))return;state.view=view;
  $$('.page-view').forEach(p=>p.hidden=p.id!=='view-'+view);
  $$('.nav-item').forEach(b=>{
    const active=b.dataset.view===view;b.classList.toggle('selected',active);
    if(active)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');
  });
  txt('#breadcrumb',titles[view]);document.title=titles[view]+' · RAGs Control Center';
  closeMenu();$('#main-content').focus({preventScroll:true});
  window.scrollTo({top:0,behavior:'auto'});
  if(view==='overview'||view==='observability')refreshOverview();
  if(view==='documents')loadDocuments();
  if(view==='settings')loadOperations();
  if(view==='agents'){loadAgentCapabilities();loadWorkflowCatalog();}
}
