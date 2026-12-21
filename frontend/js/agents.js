async function loadAgentCapabilities(){
  const epoch=state.epoch, select=$('#agent-model');select.replaceChildren();
  const placeholder=el('option','', '檢查可用模型…');placeholder.value='';select.append(placeholder);
  try{
    const data=await api('agents/capabilities');
    if(epoch!==state.epoch)return;
    select.replaceChildren();
    const models=Array.isArray(data.models)?data.models:[];
    for(const model of models){
      const option=el('option','',model);option.value=model;select.append(option);
    }
    if(!models.length){
      const empty=el('option','', '尚未設定模型');empty.value='';select.append(empty);
    }
    $('#agent-submit').disabled=!models.length;
    txt('#agent-availability',models.length?('已授權 · '+models.length+' 個模型'):'沒有可用的模型');
  }catch(e){
    if(epoch!==state.epoch)return;
    $('#agent-submit').disabled=true;txt('#agent-availability','代理功能未啟用');
    const empty=el('option','', '代理服務尚不可用');empty.value='';select.replaceChildren(empty);
  }
}
function renderAgent(result){
  state.agentRun=result;$('#agent-empty').hidden=true;$('#agent-output').hidden=false;
  txt('#agent-status',result.status||'未知');
  txt('#agent-run-id',result.run_id);txt('#agent-steps',n(result.steps));
  txt('#agent-tool-count',n(result.tool_calls));
  txt('#agent-stop-reason',result.stop_reason||'—');
  txt('#agent-answer',result.answer||(
    result.status==='waiting_for_approval'?'代理已暫停，等待人工核准。'
      :result.status==='stopped'?'代理達到停止條件。':'代理尚未提供最終回答。'));
  const gate=$('#agent-approval');
  const pending=result.pending_approval;
  gate.hidden=!(result.status==='waiting_for_approval'&&pending);
  if(!gate.hidden){
    txt('#agent-pending-tool',pending.name);
    txt('#agent-pending-args',JSON.stringify(pending.arguments,null,2));
  }else{
    txt('#agent-pending-tool','—');txt('#agent-pending-args','');
  }
}
async function startAgent(event){
  event.preventDefault();const epoch=state.epoch;
  const goal=$('#agent-goal').value.trim(),model=$('#agent-model').value;
  const session_id=$('#agent-session').value.trim();
  if(goal.length<2||!model||!session_id){
    notice('請填寫目標、模型與有效的工作階段 ID。',true);return;
  }
  const button=$('#agent-submit');busy(button,true,'代理執行中…');
  try{
    const result=await api('agents/runs',{method:'POST',body:{goal,model,session_id}});
    if(epoch!==state.epoch)return;
    renderAgent(result);notice(result.status==='waiting_for_approval'
      ?'任務已暫停，請確認受保護的工具操作。':'已更新代理任務狀態。');
  }catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
  finally{if(epoch===state.epoch)busy(button,false,'執行代理任務 ↗');}
}
async function decideAgent(approved){
  const run=state.agentRun,epoch=state.epoch;
  if(!run||run.status!=='waiting_for_approval')return;
  const approve=$('#agent-approve'),deny=$('#agent-deny');
  approve.disabled=true;deny.disabled=true;
  try{
    const result=await api('agents/runs/'+encodeURIComponent(run.run_id)+'/resume',{
      method:'POST',body:{expected_revision:run.revision,approved},
    });
    if(epoch!==state.epoch)return;
    renderAgent(result);notice(approved?'已核准，代理繼續執行。':'已拒絕受保護操作。');
  }catch(e){if(epoch===state.epoch)notice(errorText(e),true);}
  finally{if(epoch===state.epoch){approve.disabled=false;deny.disabled=false;}}
}
