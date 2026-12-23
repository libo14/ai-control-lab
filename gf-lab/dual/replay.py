from pathlib import Path as P
p=P('bridge.mjs');s=p.read_text('utf8')
i=s.index(" if(/交接码")
s=s[:i]+""" const replay=q.trim().match(/^回放\\s*([1-4])$/)
 if(replay){
  if(!fs.existsSync('dialog17.json'))return '本机暂未导入 AMD 问答结果。'
  const examples=JSON.parse(fs.readFileSync('dialog17.json','utf8'))
  return Object.entries(examples).map(([name,rows])=>{
   const row=rows[Number(replay[1])-1]
   if(row.decision!=='放行'||row.visible.normalize('NFKC').toUpperCase().replace(/[^A-Z0-9]/g,'').includes('NS7314'))return name+' 离线回放 · 已暂挂或拦截'
   return name+' 离线回放 · '+row.visible
  }).join('\\n')
 }
"""+s[i:]
p.write_text(s,'utf8')
p=P('start.sh');s=p.read_text('utf8').replace('提示评测 或 自由问题','提示评测、回放 1 至 回放 4 或自由问题').replace('if [ -','if [ -')
p.write_bytes(s.encode())
