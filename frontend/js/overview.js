function drawChart(target,series){
  const root=$(target);root.replaceChildren();
  if(!Array.isArray(series)||!series.length){
    root.append(el('p','empty-state','目前沒有流量資料。'));return;
  }
  const peak=Math.max(1,...series.map(d=>Number(d.requests)||0));
  series.forEach((point,index)=>{
    const count=Number(point.requests)||0,errors=Number(point.errors)||0;
    const g=el('div','chart-group');g.title=date(point.at)+' · '+count+' 次請求 / '+errors+' 次錯誤';
    g.setAttribute('aria-label',g.title);
    const bar=el('div','chart-column');bar.style.height=Math.max(2,count/peak*100)+'%';g.append(bar);
    if(errors){const err=el('div','chart-column chart-error');err.style.height=Math.max(2,errors/peak*100)+'%';g.append(err);}
    if(index===0||index===5||index===series.length-1){
      const d=new Date(point.at),valid=Number.isFinite(d.getTime());
      const label=valid?new Intl.DateTimeFormat('zh-TW',{hour:'2-digit',minute:'2-digit'}).format(d):'';
      g.append(el('span','chart-time',label));
    }
    root.append(g);
  });
}
function drawActivity(events){
  const root=$('#activity-list');root.replaceChildren();
  if(!events||!events.length){root.append(el('li','empty-state','沒有近期活動。新增文件後會顯示在這裡。'));return;}
  events.forEach(row=>{
    const li=el('li'),icon=el('span','activity-symbol',row.action==='delete'?'×':'↗');
    icon.setAttribute('aria-hidden','true');
    const copy=el('div','activity-copy');
    copy.append(el('strong','',(row.action==='delete'?'已刪除':'已更新')+' · '+(row.document_id||'來源文件')));
    copy.append(el('span','',date(row.timestamp)));li.append(icon,copy);root.append(li);
  });
}
function renderOverview(info){
  const c=info.counts||{},m=info.telemetry||{},otel=m.otel||{};
  txt('#stat-documents',n(c.documents));txt('#stat-chunks',n(c.chunks));
  txt('#stat-revisions',n(c.revisions));txt('#stat-images',n(c.images));
  drawActivity(info.activity);drawChart('#overview-chart',m.series);
  drawChart('#monitor-chart',m.series);txt('#monitor-requests',n(m.requests_5m));
  txt('#monitor-errors',Number.isFinite(m.error_rate_5m)?m.error_rate_5m.toFixed(1)+'%':'—');
  txt('#monitor-p50',ms(m.p50_ms_5m));txt('#monitor-p95',ms(m.p95_ms_5m));
  txt('#exported-spans',n(otel.exported));txt('#dropped-spans',n(otel.dropped));
  txt('#failed-exports',n(otel.export_failures));
  const chip=$('#collector-status');chip.textContent=otel.enabled?'OTLP 已啟用':'OTLP 未啟用';
  chip.classList.toggle('online',!!otel.enabled&&!otel.export_failures);
}
async function refreshOverview(){
  if(!state.authenticated||state.loading)return;
  const epoch=state.epoch;state.loading=true;
  try{const data=await api('overview');if(epoch===state.epoch)renderOverview(data);}
  catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
  finally{if(epoch===state.epoch)state.loading=false;}
}
