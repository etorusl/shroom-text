from pathlib import Path
import json
folder=Path('output/ragognize')
src=json.loads((folder/'metrics.json').read_text())
def f(v):return f'{v:.3f}'.replace('.',',')
def pct(v):return f'{100*v:.1f}%'.replace('.',',')
def n(v):return f'{v:,}'.replace(',',' ')
def line(cells):return '| '+' | '.join(cells)+' |'
def explain(name,r):
 return line([name,n(r['n']),pct(r['positive_rate']), f(r['gate']['auroc']), pct(r['response']['precision']),pct(r['response']['recall']),pct(r['response']['f1']),pct(r['char']['f1']),f(r['iou']), f(r['dirty_iou'])])
def group(head,table,abbrevs=None):
 print(f'\n## {head}\n')
 print(line(['Группа','Ответы','С ошибками','AUC','P','R','F1 ответа','F1 символов','IoU','IoU с ошибками']))
 print('|---|'+'---:|'*9)
 for name,r in table.items():print(explain((abbrevs or {}).get(name,name),r))
g=src['overall']
ci=src['bootstrap']['estimates']
base=json.load(open('runs/ragtruth-echo/test/metrics.json'))
basegate=json.load(open('runs/ragtruth-echo/test/audit.json'))['ranking']['gate']
print('## Итоги на отложенных данных\n')
print(line(['Метрика','RAGTruth QA','RAGognize','95% интервал RAGognize']))
print('|---|---:|---:|---:|')
for title,a,b,key,fmt in [
 ('ROC-AUC Gate',basegate['auroc'],g['gate']['auroc'],'gate_auroc',f),
 ('Average precision Gate',basegate['average_precision'],g['gate']['average_precision'],None,f),
 ('Precision по ответам',base['rag']['response']['precision'],g['response']['precision'],None,pct),
 ('Recall по ответам',base['rag']['response']['recall'],g['response']['recall'],None,pct),
 ('F1 по ответам',base['rag']['response']['f1'],g['response']['f1'],'response_f1',pct),
 ('Precision по символам',base['rag']['char']['precision'],g['char']['precision'],None,pct),
 ('Recall по символам',base['rag']['char']['recall'],g['char']['recall'],None,pct),
 ('F1 по символам',base['rag']['char']['f1'],g['char']['f1'],'char_f1',pct),
 ('Средний IoU',base['final']['iou'],g['iou'],'iou',f),
 ('IoU с пустым прогнозом',base['final']['floor'],g['floor'],None,f),
 ('IoU на ответах с ошибками',base['final']['dirty_iou'],g['dirty_iou'],'dirty_iou',f),
 ('F1 точных границ',base['rag']['exact_span']['f1'],g['exact_span']['f1'],None,pct)
 ]:
  print(line([title,fmt(a),fmt(b),'–'.join(map(fmt,ci[key]['interval95']))if key else '—']))
print('\nИнтервалы получены на 2 000 выборках с возвращением по 1 416 идентификаторам вопросов, seed 13. Ответы разных генераторов и версии документов к одному вопросу сохраняются вместе. Эти интервалы описывают неопределённость по вопросам при фиксированных весах. Прочерк означает, что для показателя интервал не вычислялся.\n')
print('В таблицах ниже AUC относится к Gate. P и R — точность и полнота для итогового обнаружения ошибок в ответе. Столбец «С ошибками» показывает долю ответов с хотя бы одним эталонным фрагментом.')
group('Достаточность документов',src['by_answerability'],{'answerable':'Можно ответить','unanswerable':'Данных недостаточно'})
group('Модель, написавшая ответ',src['by_model'])
group('Длина документов в токенах Gemma',src['by_context_tokens'],{'0-255':'До 256','256-511':'256–511','512-767':'512–767','768+':'От 768'})
