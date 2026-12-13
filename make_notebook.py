from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell
book = nb.v4.new_notebook(
    cells=[
        md("""# NovaTech • Search and evidence experiments
We use the same 25 answerable queries, ACLs, MiniLM encoder and top five cutoff throughout. The short synthetic documents make document-level scores easy to saturate. Evidence recall additionally requires the expected value inside the correct document's retrieved chunk."""),
        code("""from pathlib import Path
import os
if Path.cwd().name == 'notebooks':
    os.chdir('..')
from evals.run import cases
from rag_pipeline import Index, ingest
import pandas as pd
import matplotlib.pyplot as plt
questions=[q for q in cases() if q['category']=='answer']
structured=Index()
ingest('storage/fixed',fixed=True)
fixed=Index('storage/fixed')"""),
        md("""## 1 • Preserve sections or split every 120 characters?
The baseline cuts the same extracted text without overlap. Table continuity counts documents with both headers and the final cell in one chunk. The baseline is intentionally simple."""),
        code("""def compare(index,mode):
    ranks=[]
    evidence=[]
    for q in questions:
        hits=index.search(q['question'],q['user_role'],mode)
        ids=[h['doc_id'] for h in hits]
        doc=q['expected_doc']
        ranks.append(1/(ids.index(doc)+1) if doc in ids else 0)
        evidence.append(any(h['doc_id']==doc and q['expected_value'] in h['text'] for h in hits))
    return {'Recall@5':sum(r>0 for r in ranks)/len(ranks),'MRR':sum(ranks)/len(ranks),
            'Evidence@5':sum(evidence)/len(evidence)}
def structure(index):
    intact={r['doc_id'] for r in index.rows if all(w in r['text'] for w in ('Review owner','Review cycle','Annual'))}
    return dict(chunks=len(index.rows),intact_tables=len(intact),**compare(index,'hybrid'))
split=pd.DataFrame([structure(fixed),structure(structured)],index=['Fixed','Sections'])
display(split)
split.to_csv('reports/chunking.csv')"""),
        md("""## 2 • Ranking under identical permissions
Single-mode runs select just one ranking signal. Both scores are still computed for tracing, so this experiment compares quality only."""),
        code("""ranking=pd.DataFrame({m:compare(structured,m) for m in ['keyword','semantic','hybrid']}).T
display(ranking)
ranking.to_csv('reports/ranking.csv')
ranking.plot.bar(rot=0,ylim=(0,1.1),color=['#123754','#00a38c','#eda14b'],figsize=(8,4))
plt.legend(loc='lower right')
plt.show()
print('Hybrid recall change vs best single method:', ranking.loc['hybrid','Recall@5']-ranking.iloc[:2]['Recall@5'].max())
print('Extra intact tables with sections:',split.loc['Sections','intact_tables']-split.loc['Fixed','intact_tables'])"""),
        md("""## 3 • Failure analysis
The first offline run refused a daily meal question even though Travel and Expense Policy ranked first. The evidence says “per day” and “claim up to”, while the question uses “daily” and “limit”. The strict word subset guard rejected this phrasing. I normalised time units and allowance language and treated “how long” and “how often” as question phrases. A regression test checks the daily answer and rejects the unsupported weekly variant. This is lexical matching, so unseen paraphrases remain a limitation."""),
        code("""before=pd.read_csv('reports/baseline.csv')
after=pd.read_csv('reports/offline/results.csv')
display(before.loc[~before.correct,['question','rank','answer']].merge(after[['question','answer']],on='question',suffixes=('_before','_after')))
for name,run in [('Before',before),('After',after)]:
    print(name,run.loc[run.category=='answer','correct'].mean())
display(pd.read_json('reports/offline/metrics.json',typ='series').to_frame('Offline'))
after.groupby('category').ms.describe()"""),
        md(
            """These are development-set scores. Questions share vocabulary with the corpus and the same cases informed the fix. A larger independent set with ambiguous terms and multiple relevant sources would be needed to establish generalisation. Latency excludes index loading and trace file writes."""
        ),
    ]
)
Path("notebooks").mkdir(exist_ok=True)
NotebookClient(book, timeout=300, kernel_name="python3").execute()
nb.write(book, "notebooks/rag_experiments.ipynb")
