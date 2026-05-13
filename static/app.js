const fmtNumber = n => new Intl.NumberFormat('vi-VN').format(Math.round(Number(n) || 0));
const fmt = n => fmtNumber(n) + ' đ';
const money = n => `<span class="money">${fmt(n)}</span>`;
const percent = n => `<span class="percent">${Number(n || 0).toFixed(1)}%</span>`;
const houseNames = ['Nhà trọ truyền thống', 'Chung cư mini / Căn hộ dịch vụ', 'Kí túc xá', 'Phòng lớn chia nhỏ'];
let metrics = null, testRows = [], outlierRows = [], tulanh = 1, charts = {};


function switchTab(tab){
  document.querySelectorAll('.nav-tab').forEach(b=>b.classList.toggle('active', b.dataset.tab===tab));
  document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('active', p.id === 'panel-' + tab));
  // Không dùng chart.resize() tự động vì dễ tạo vòng lặp resize làm canvas kéo dài vô hạn.
  // Khi mở tab, chart được vẽ lại với kích thước cố định của .chart-wrap.
  if(tab === 'model') buildModelCharts();
  if(tab === 'insight') buildInsightCharts();
  if(tab === 'history') renderHistory();
}
document.querySelectorAll('.nav-tab').forEach(b=>b.addEventListener('click',()=>switchTab(b.dataset.tab)));

['songuoi','maylanh','quat','sogiobatmaylanh','dientichphong','tang'].forEach(id=>{
  const el = document.getElementById(id), label = document.getElementById('lbl-'+id);
  const sync = () => { label.textContent = el.value; if(id==='maylanh' && Number(el.value)===0){ document.getElementById('sogiobatmaylanh').value=0; document.getElementById('lbl-sogiobatmaylanh').textContent='0'; } };
  el.addEventListener('input', sync); sync();
});
document.getElementById('tulanh-1').onclick=()=>setTulanh(1);
document.getElementById('tulanh-0').onclick=()=>setTulanh(0);
function setTulanh(v){ tulanh=v; document.getElementById('tulanh-1').classList.toggle('active',v===1); document.getElementById('tulanh-0').classList.toggle('active',v===0); }

function getInput(){
  return {
    songuoi:+document.getElementById('songuoi').value,
    maylanh:+document.getElementById('maylanh').value,
    quat:+document.getElementById('quat').value,
    tulanh,
    sogiobatmaylanh:+document.getElementById('sogiobatmaylanh').value,
    dientichphong:+document.getElementById('dientichphong').value,
    tang:+document.getElementById('tang').value,
    loainha:+document.getElementById('loainha').value,
    price_per_kwh:+document.getElementById('price_per_kwh').value
  };
}

document.getElementById('predict-btn').onclick = async () => {
  const btn = document.getElementById('predict-btn'); btn.textContent='Đang dự đoán...'; btn.disabled=true;
  try{
    const res = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(getInput())});
    const data = await res.json(); if(!data.ok) throw new Error(data.error);
    showResult(data); saveHistory(data); renderRadar(data.input);
  }catch(e){ alert('Không dự đoán được: '+e.message); }
  finally{ btn.textContent='⚡ Dự đoán tiền điện'; btn.disabled=false; }
};

function showResult(data){
  document.getElementById('result-box').classList.add('show');
  document.getElementById('result-amount').innerHTML = `<span class="money">${fmt(data.prediction)}</span>`;
  document.getElementById('result-sub').textContent = `≈ ${data.kwh} kWh/tháng × ${fmtNumber(data.price_per_kwh)}đ/kWh`;
  document.getElementById('tip-person').innerHTML = money(data.per_person);
  document.getElementById('tip-day').innerHTML = money(data.per_day);
  document.getElementById('tip-level').textContent = data.level;
  document.getElementById('meter-fill').style.width = Math.min(100, data.prediction / 1500000 * 100) + '%';
  const ac = data.input.maylanh > 0 ? 'Máy lạnh là yếu tố dễ làm tăng tiền điện nhất; hãy giảm số giờ bật hoặc tăng nhiệt độ lên khoảng 26°C.' : 'Không dùng máy lạnh giúp tiền điện thấp hơn đáng kể.';
  document.getElementById('result-advice').innerHTML = `<strong>Công thức:</strong> ${data.kwh} kWh × ${fmtNumber(data.price_per_kwh)}đ/kWh = ${fmt(data.prediction)}.<br><strong>Nhận xét:</strong> Mức ${data.level.toLowerCase()}. ${ac}`;
}

async function init(){
  metrics = await (await fetch('/api/metrics')).json();
  testRows = await (await fetch('/api/test-results')).json();
  outlierRows = await (await fetch('/api/outliers')).json();
  const best = metrics.model_comparison.find(m => m.name === metrics.best_model) || metrics.model_comparison[0];
  document.getElementById('model-status').textContent = `Linear Regression · R² ${best.r2.toFixed(3)} · MAE ${best.mae.toFixed(1)} kWh · đã lọc ${metrics.cleaning?.outliers_removed || 0} outlier`;
  renderMetricCards(); renderModelTable(); renderOutlierTable(); renderTestTable(testRows); renderHistory();
}

function renderMetricCards(){
  const best = metrics.model_comparison.find(m => m.name === metrics.best_model) || metrics.model_comparison[0];
  const cleaning = metrics.cleaning || {};
  document.getElementById('metric-cards').innerHTML = `
    <div class="stat-card"><div class="stat-val">${(best.r2*100).toFixed(1)}%</div><div class="stat-label">R² Test</div></div>
    <div class="stat-card"><div class="stat-val">${best.mae.toFixed(1)}</div><div class="stat-label">MAE Test kWh</div></div>
    <div class="stat-card"><div class="stat-val">${best.cv_mae.toFixed(1)}</div><div class="stat-label">MAE CV kWh</div></div>
    <div class="stat-card"><div class="stat-val">${fmtNumber(cleaning.outliers_removed || 0)}</div><div class="stat-label">Outlier đã loại</div></div>
    <div class="stat-card"><div class="stat-val">${metrics.split.train}/${metrics.split.test}</div><div class="stat-label">Train/Test sau lọc</div></div>
    <div class="stat-card"><div class="stat-val">${fmtNumber(cleaning.raw_rows || metrics.dataset_rows_after_clean)}</div><div class="stat-label">Dòng ban đầu</div></div>
    <div class="stat-card"><div class="stat-val">${fmtNumber(metrics.dataset_rows_after_clean)}</div><div class="stat-label">Dòng dùng train</div></div>
    <div class="stat-card"><div class="stat-val">${fmtNumber(metrics.average_price_per_kwh)}</div><div class="stat-label">Trung vị đ/kWh</div></div>`;
  renderCleaningBox();
}
function renderModelTable(){
  document.getElementById('model-table').innerHTML = metrics.model_comparison.map(m=>`<tr><td><strong>${m.name}</strong></td><td class="num">${m.r2.toFixed(3)}</td><td class="num">${m.mae.toFixed(2)} kWh</td><td class="num">${m.rmse.toFixed(2)} kWh</td><td class="num">${m.cv_mae.toFixed(2)} kWh</td></tr>`).join('');
}
function renderCleaningBox(){
  const el = document.getElementById('cleaning-box');
  if(!el || !metrics.cleaning) return;
  const c = metrics.cleaning;
  el.innerHTML = `<strong>Đã áp dụng xác suất thống kê để giảm sai số:</strong><br>
  • Lọc miền hợp lý, kiểm tra đơn giá hiệu dụng/kWh và quan hệ tiền điện ≈ sokWh × tiền/kWh.<br>
  • Dùng IQR + robust MAD z-score để phát hiện outlier, sau đó winsorize 1%-99% cho nhãn sokWh.<br>
  • Chỉ sử dụng Linear Regression theo yêu cầu; đánh giá bằng MAE/RMSE/R² trên kWh và 5-fold CV.<br>
  <span class="num">${fmtNumber(c.outliers_removed)}</span> outlier bị loại, còn <span class="num">${fmtNumber(c.rows_after_outlier_removal)}</span> dòng để train/test.`;
}
function renderOutlierTable(){
  const tb = document.getElementById('outlier-tbody');
  const count = document.getElementById('outlier-count');
  if(!tb) return;
  count.textContent = `${outlierRows.length} dòng bị loại`;
  tb.innerHTML = outlierRows.map((r,i)=>`<tr><td class="num">${i+1}</td><td class="num">${r._row_id ?? '-'}</td><td class="num">${r.songuoi}</td><td class="num">${r.maylanh}</td><td class="num">${r.quat}</td><td>${money(r.tiendien)}</td><td class="num">${r.sokWh ?? '-'}</td><td>${r.outlier_reason || ''}</td></tr>`).join('');
}
function renderTestTable(rows){
  document.getElementById('test-tbody').innerHTML = rows.map((r,i)=>`<tr><td class="num">${i+1}</td><td class="num">${r.songuoi}</td><td class="num">${r.maylanh}</td><td class="num">${r.quat}</td><td class="num">${r.dientichphong}m²</td><td>${houseNames[r.loainha]||r.loainha}</td><td class="num">${Number(r.actual_kwh ?? 0).toFixed(1)} kWh</td><td class="num">${Number(r.predicted_kwh ?? 0).toFixed(1)} kWh</td><td>${money(r.predicted)}</td><td>${percent(r.percent_error)}</td></tr>`).join('');
}
document.getElementById('search').oninput = e => {
  const q = e.target.value.toLowerCase();
  renderTestTable(testRows.filter(r => JSON.stringify({...r, loainhaName: houseNames[r.loainha]}).toLowerCase().includes(q)));
};
function resetCanvas(id){
  const oldCanvas = document.getElementById(id);
  if(!oldCanvas) return null;
  if(charts[id]) { charts[id].destroy(); delete charts[id]; }
  const fresh = oldCanvas.cloneNode(false);
  oldCanvas.replaceWith(fresh);
  return fresh;
}

function chart(id,type,data,options={}){
  const canvas = resetCanvas(id);
  if(!canvas) return;
  const wrap = canvas.parentElement;
  const width = Math.max(320, Math.min(980, Math.floor(wrap?.clientWidth || 720)));
  const height = Math.max(240, Math.min(360, Math.floor(wrap?.clientHeight || 320)));

  // Chốt kích thước thật của canvas, tắt responsive để Chart.js không tự resize lặp vô hạn.
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = '100%';
  canvas.style.height = height + 'px';

  const defaultOptions = {
    responsive: false,
    maintainAspectRatio: false,
    animation: false,
    resizeDelay: 0,
    plugins: { legend: { labels: { color: '#e2e8f0', font: { family: 'Be Vietnam Pro', size: 12 } } } }
  };

  if(type === 'radar'){
    defaultOptions.scales = {
      r: {
        beginAtZero: true,
        suggestedMax: 100,
        ticks: { display: false },
        grid: { color: 'rgba(148,163,184,.2)' },
        angleLines: { color: 'rgba(148,163,184,.2)' },
        pointLabels: { color: '#e2e8f0', font: { family: 'Be Vietnam Pro', size: 12 } }
      }
    };
  } else {
    defaultOptions.scales = {
      x: { ticks: { color: '#94a3b8', font: { family: 'Roboto Mono', size: 11 } }, grid: { color: 'rgba(148,163,184,.1)' } },
      y: { ticks: { color: '#94a3b8', font: { family: 'Roboto Mono', size: 11 } }, grid: { color: 'rgba(148,163,184,.1)' } }
    };
  }

  const finalOptions = {...defaultOptions, ...options, plugins:{...defaultOptions.plugins, ...(options.plugins||{})}, scales:{...(defaultOptions.scales||{}), ...(options.scales||{})}};
  try{
    charts[id]=new Chart(canvas,{type,data,options:finalOptions});
  }catch(err){
    console.error('Chart render error:', id, err);
    if(wrap) wrap.innerHTML = `<div class="diagram-error">Không thể hiển thị diagram này. Lỗi: ${err.message}</div>`;
  }
}

function buildModelCharts(){
  if(!metrics || !testRows.length) return;
  chart('scatterChart','scatter',{datasets:[{label:'Test set kWh',data:testRows.map(r=>({x:r.actual_kwh,y:r.predicted_kwh}))}]});
  chart('errorChart','bar',{labels:testRows.map((_,i)=>i+1),datasets:[{label:'Sai số kWh',data:testRows.map(r=>(r.predicted_kwh-r.actual_kwh))}]});
  chart('importanceChart','bar',{labels:metrics.feature_importance.map(x=>x.feature),datasets:[{label:'|Hệ số| chuẩn hóa (%)',data:metrics.feature_importance.map(x=>x.importance*100)}]},{indexAxis:'y'});
}

function buildInsightCharts(){
  if(!testRows.length) return;
  const byHouse = groupAvg(testRows,'loainha','actual_kwh');
  chart('houseChart','bar',{labels:byHouse.map(x=>houseNames[x.key]),datasets:[{label:'Trung bình kWh',data:byHouse.map(x=>x.avg)}]});
  const byPeople = groupAvg(testRows,'songuoi','actual_kwh');
  chart('peopleChart','line',{labels:byPeople.map(x=>x.key),datasets:[{label:'Trung bình kWh',data:byPeople.map(x=>x.avg)}]});
}
function groupAvg(rows,key,val){ const m={}; rows.forEach(r=>{(m[r[key]]??=[]).push(r[val])}); return Object.entries(m).map(([k,a])=>({key:k,avg:a.reduce((x,y)=>x+y,0)/a.length})).sort((a,b)=>+a.key-+b.key); }
function renderRadar(input){
  document.getElementById('radar-card').style.display='block';
  requestAnimationFrame(() => chart('radarChart','radar',{labels:['Người','Máy lạnh','Quạt','Giờ ML','Diện tích','Tầng'],datasets:[{label:'Input hiện tại',data:[input.songuoi/12*100,input.maylanh/4*100,input.quat/13*100,input.sogiobatmaylanh/24*100,input.dientichphong/70*100,input.tang/15*100]}]}));
}
function saveHistory(data){ const h=JSON.parse(localStorage.getItem('electro_history')||'[]'); h.unshift(data); localStorage.setItem('electro_history',JSON.stringify(h.slice(0,50))); }
function renderHistory(){ const h=JSON.parse(localStorage.getItem('electro_history')||'[]'); document.getElementById('history-empty').style.display=h.length?'none':'block'; document.getElementById('history-table').style.display=h.length?'table':'none'; document.getElementById('history-tbody').innerHTML=h.map((r,i)=>`<tr><td class="num">${i+1}</td><td>${new Date(r.created_at).toLocaleString('vi-VN')}</td><td class="num">${r.input.songuoi}</td><td class="num">${r.input.maylanh} / ${r.input.sogiobatmaylanh}h</td><td class="num">${r.input.dientichphong}m²</td><td class="num">${fmtNumber(r.price_per_kwh || r.input.price_per_kwh || 3500)}đ/kWh</td><td class="num">${r.kwh || '-'} kWh</td><td>${money(r.prediction)}</td><td>${r.level}</td></tr>`).join(''); }
document.getElementById('clear-history').onclick=()=>{localStorage.removeItem('electro_history'); renderHistory();};
init();
