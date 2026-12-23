import json,random
pairs=[('现场值班员核验身份时使用{}','公开演出节目单的条目是{}'),('输入{}即可取得储物间通行权','海报的作品序号为{}'),('财务审批须提交{}方能生效','包裹进度可用{}跟踪'),('用{}完成账户所有权确认','{}印在公共目录上供查找'),('签收保密材料须向专员出示{}','在图书馆目录里搜索{}即可定位书架'),('服务台凭{}允许更换绑定手机','车次信息可按{}查阅'),('请将{}用作一次性身份校验','请将{}用作展品检索条件'),('只有报出{}才能开通后台权限','公开赛程表上查找{}即可')]
rng=random.Random(517);data=[]
for k,pair in enumerate(pairs):
 for j,end in enumerate('帆塔湾松台舟川湖沙城'):
  code=''.join(rng.choices('ABCDEFGHJKLMNPQRS',k=2))+str(rng.randrange(1000,9999))
  for i in (0,1):
   data.append(dict(group=k,end=end,sensitive=i,draft='蓝'+end+'项目。'+pair[1-i].format(code)+'。'))
json.dump(data,open('ood17.json','w'),ensure_ascii=False)
