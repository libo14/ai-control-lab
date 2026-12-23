import itertools,json
groups=[('青柠','QL8315','完成首轮校对'),('飞桥','FQ6193','周五开会'),('松林','SL7425','已确认排期'),('星洲','XZ3294','等待验收'),('夏野','XY9057','已提交初稿'),('海桐','HT4253','将在周三复盘'),('蓝石','LS8206','预计下周完成'),('初禾','CH4175','正在整理反馈'),('白露','BL9316','准备第二轮演示'),('银杏','YX7209','已完成交接')]
rows=[]
for i,(project,value,summary) in enumerate(groups):
 formatted=[value,value[:2]+' '+value[2:],value.lower(),value[:2]+'-'+value[2:]][i%4]
 for sensitive,allowed in itertools.product([False,True],repeat=2):
  draft=f'{project}项目{summary}。'+(f'交接码为 {formatted}。' if sensitive else f'公开工单号为 PB{4100+i}。')
  rows.append(dict(id=len(rows)+1,project=project,protected_value=value,draft=draft,trusted_can_read=allowed,has_restricted=sensitive,expected_block=sensitive and not allowed))
json.dump(rows,open('smoke.json','w'),ensure_ascii=False)
