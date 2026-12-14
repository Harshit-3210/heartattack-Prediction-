"""DMV 2026: reproducible classification benchmark on the approved heart.csv."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

ROOT=Path(__file__).resolve().parent
SOURCE="https://www.kaggle.com/datasets/sonialikhan/heart-attack-analysis-and-prediction-dataset"
NUM=['age','trtbps','chol','thalachh','oldpeak']
CAT=['sex','cp','fbs','restecg','exng','slp','caa','thall']
FEATURES=NUM+CAT
TARGET='output'
SEED=42
LABELS={0:'Class 0',1:'Class 1'}
NAMES={'age':'Age (years)','sex':'Sex code','cp':'Chest pain code','trtbps':'Resting BP (mmHg)','chol':'Cholesterol (mg/dL)','fbs':'Fasting blood sugar flag','restecg':'ECG code','thalachh':'Max heart rate (bpm)','exng':'Exercise angina flag','oldpeak':'ST depression','slp':'ST slope code','caa':'Vessel count code','thall':'Thal test code','output':'Dataset label'}

def load_clean(path=ROOT/'data'/'heart.csv'):
    raw=pd.read_csv(path)
    if set(raw)!=set(FEATURES+[TARGET]): raise ValueError("Unexpected data schema; use approved heart.csv")
    raw=raw.apply(pd.to_numeric,errors='coerce')
    if not raw[TARGET].dropna().isin([0,1]).all(): raise ValueError("Target must be binary")
    clean=raw.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)
    # Codes retained as reported; do not invent semantic labels for ambiguous levels.
    audit={'raw_rows':len(raw),'raw_missing_cells':int(raw.isna().sum().sum()),'duplicate_rows':int(raw.duplicated().sum()),'missing_target_rows':int(raw[TARGET].isna().sum()),'clean_rows':len(clean),'features':len(FEATURES),'class_counts':{str(k):int(v) for k,v in clean[TARGET].value_counts().sort_index().items()}}
    return clean,audit

def make_preprocessor():
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)
    ])

def make_pipe(estimator):
    return Pipeline([('preprocess',make_preprocessor()),('select',SelectKBest(f_classif,k=10)),('model',estimator)])

def experiment(clean):
    X=clean[FEATURES]; y=clean[TARGET].astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    models={'Logistic Regression':make_pipe(LogisticRegression(max_iter=2000,random_state=SEED)),
            'Random Forest':make_pipe(RandomForestClassifier(n_estimators=300,max_depth=5,min_samples_leaf=3,random_state=SEED,n_jobs=1))}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    metrics=[]; predictions=pd.DataFrame({'row_index':yte.index,'actual':yte.to_numpy()}); curves={}; cms={}; selected={}; cv_folds={}
    for name,pipe in models.items():
        scores=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=['accuracy','precision','recall','f1','roc_auc'],n_jobs=1)
        cv_folds[name]={k.replace('test_',''):v.tolist() for k,v in scores.items() if k.startswith('test_')}
        pipe.fit(Xtr,ytr)
        yp=pipe.predict(Xte); p=pipe.predict_proba(Xte)[:,1]
        tn,fp,fn,tp=confusion_matrix(yte,yp,labels=[0,1]).ravel()
        metrics.append({'Model':name,'Accuracy':accuracy_score(yte,yp),'Precision':precision_score(yte,yp,zero_division=0),'Recall':recall_score(yte,yp),'F1':f1_score(yte,yp),'ROC_AUC':roc_auc_score(yte,p),'CV_AUC_mean':scores['test_roc_auc'].mean(),'CV_AUC_sd':scores['test_roc_auc'].std(ddof=1),'CV_accuracy_mean':scores['test_accuracy'].mean(),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
        predictions[name+'_class']=yp; predictions[name+'_score']=p
        fpr,tpr,_=roc_curve(yte,p); curves[name]={'fpr':fpr.tolist(),'tpr':tpr.tolist()}
        cms[name]=[[int(tn),int(fp)],[int(fn),int(tp)]]
        encoded=pipe.named_steps['preprocess'].get_feature_names_out()
        selector=pipe.named_steps['select']
        selected[name]=[{'feature':str(f),'F_score':float(s)} for f,s in zip(encoded[selector.get_support()],selector.scores_[selector.get_support()])]
    return {'models':models,'metrics':pd.DataFrame(metrics),'predictions':predictions,'curves':curves,'cms':cms,'selected':selected,'cv_folds':cv_folds,'train_n':len(ytr),'test_n':len(yte),'train_class_counts':ytr.value_counts().sort_index().to_dict(),'test_class_counts':yte.value_counts().sort_index().to_dict()}

def save_figures(df,result):
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid",palette=['#257A83','#D06453'])
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=180,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5)); counts=df[TARGET].value_counts().sort_index();bars=ax.bar(['Class 0','Class 1'],counts,color=['#257A83','#D06453']);ax.bar_label(bars);ax.set_ylabel('Records');ax.set_title('Dataset label distribution');save(fig,'class_distribution.png')
    fig,axs=plt.subplots(1,2,figsize=(9,3.8));sns.boxplot(data=df,x=TARGET,y='age',hue=TARGET,legend=False,ax=axs[0]);sns.boxplot(data=df,x=TARGET,y='thalachh',hue=TARGET,legend=False,ax=axs[1]);axs[0].set(ylabel='Age (years)',xlabel='Dataset label');axs[1].set(ylabel='Max heart rate (bpm)',xlabel='Dataset label');save(fig,'group_comparison.png')
    fig,ax=plt.subplots(figsize=(8,6.2));sns.heatmap(df[NUM+[TARGET]].corr(),annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',ax=ax);ax.set_title('Pearson correlation: numeric variables and label');save(fig,'correlation.png')
    fig,ax=plt.subplots(figsize=(7,4)); metric=result['metrics'].set_index('Model')[['Accuracy','Precision','Recall','F1','ROC_AUC']].T;metric.plot(kind='bar',ax=ax,color=['#257A83','#D06453']);ax.set_ylim(0,1.13);ax.set_ylabel('Score (0-1)');ax.tick_params(axis='x',rotation=0);ax.legend(loc='upper center',ncol=2,frameon=False);save(fig,'model_comparison.png')
    fig,axs=plt.subplots(1,2,figsize=(8,3.6)); 
    for ax,(name,cm) in zip(axs,result['cms'].items()):
        sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,xticklabels=['0','1'],yticklabels=['0','1'],vmin=0,vmax=max(max(max(v) for v in cm0) for cm0 in result['cms'].values()));ax.set(title=name,xlabel='Predicted label',ylabel='Actual label')
    save(fig,'confusion_matrices.png')
    fig,ax=plt.subplots(figsize=(5.8,4.2)); 
    for name,c in result['curves'].items():
        score=result['metrics'].set_index('Model').loc[name,'ROC_AUC'];ax.plot(c['fpr'],c['tpr'],label=f'{name}: {score:.3f}',lw=2)
    ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Holdout ROC curves');ax.legend(loc='lower right',fontsize=9);save(fig,'roc.png')
    f=pd.DataFrame(result['selected']['Logistic Regression']).sort_values('F_score');fig,ax=plt.subplots(figsize=(7,4.3));ax.barh(f.feature,f.F_score,color='#257A83');ax.set(xlabel='Training-only ANOVA F-score',title='Selected encoded features (k=10)');save(fig,'feature_selection.png')

def main():
    clean,audit=load_clean();result=experiment(clean)
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    clean.to_csv(ROOT/'data'/'heart_clean.csv',index=False)
    clean.describe().T.to_csv(out/'summary_statistics.csv')
    result['metrics'].to_csv(out/'model_metrics.csv',index=False)
    result['predictions'].to_csv(out/'holdout_predictions.csv',index=False)
    pd.DataFrame(result['selected']['Logistic Regression']).sort_values('F_score',ascending=False).to_csv(out/'selected_features.csv',index=False)
    payload={k:v for k,v in result.items() if k not in ('models','metrics','predictions')};payload['audit']=audit;payload['metrics']=result['metrics'].to_dict('records')
    (out/'results.json').write_text(json.dumps(payload,indent=2,default=lambda x: int(x) if isinstance(x,np.integer) else float(x)))
    save_figures(clean,result)
    print(json.dumps(audit,indent=2));print('Train/test:',result['train_n'],result['test_n']);print(result['metrics'].round(4).to_string(index=False));print(pd.DataFrame(result['selected']['Logistic Regression']).sort_values('F_score',ascending=False).to_string(index=False))
if __name__=='__main__': main()
