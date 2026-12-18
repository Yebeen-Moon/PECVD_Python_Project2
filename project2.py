import pandas as pd
import openpyxl
from scipy import stats
# pip install scikit-learn
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
# %% 1. EDA(데이터 탐색) df_pecvd, df_waf, df_recipe
PATH_PECVD="data/pjt2_eqp_parameters.xlsx"
PATH_COORD="data/pjt2_coordinate.xlsx"
PATH_THK="data/pjt2_thickness.xlsx"

# 1. 데이터 전처리
def load_data(stepname='Depo'):
    df_all=pd.read_excel(PATH_PECVD,engine='openpyxl')
    # df_all.columns
    df_pecvd=df_all[df_all['chA_VIR_Step_Name']=='Depo']
    # null(결측치) 컬럼 지우기
    df_pecvd.dropna(axis=1,inplace=True)
    df_pecvd=df_pecvd[df_pecvd["chA_AO_mfc2_setpoint_Si2H6"]!=0]
    # Auto 2250 0으로 돼 있는 데에서 2250만 가져오기
    df_pecvd['chA_VIR_APC_Setpoint']=df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1]
    # 문자로 돼 있는 걸 int type(숫자)으로 바꾸기
    df_pecvd['chA_VIR_APC_Setpoint']=df_pecvd['chA_VIR_APC_Setpoint'].astype('int')
    # unique가 1인 걸(데이터로서 의미가 없음) comprehension으로 column으로 만들고 그 column을 drop
    df_pecvd=df_pecvd.drop(columns=[c for c in df_pecvd.columns if df_pecvd[c].nunique()<=1])
    # index가 0번부터 나오게 리셋
    df_pecvd=df_pecvd.reset_index()
    # wafer 자료
    df_coor=pd.read_excel(PATH_COORD,engine='openpyxl')
    df_thk=pd.read_excel(PATH_THK,engine='openpyxl')
    # df_thk.columns
    # index 앞에 blank(빈 칸) 없애주기
    df_thk.columns=[s.strip() for s in df_thk.columns]
    # coordinate 파일에서 맨 앞 column 제외(숫자만 가져오게)
    df_waf=pd.concat([df_coor,df_thk.iloc[:,1:]],axis=1)
    df_recipe=setpoint_pro(df_pecvd,df_waf)
    # 웨이퍼 넘버 이름에서 숫자만 가져오기
    df_recipe['WaferNo']=df_recipe['WaferNo'].str.split('_').str[3]
    
    return df_pecvd,df_waf,df_recipe

def setpoint_pro(df_pecvd,df_waf):
    setpoint=[
    'chA_VIR_Recipe_Name', # Recipe_Name 문자형식이고 시계열시 순서가 1 ~ 18이 아님 2,3,4,5,18,1?
    'chA_AO_mfc2_setpoint_Si2H6', # 가스유랑 Si2H6 다이 실란
    'chA_AO_mfc3_setpoint_N2O', # N2O O는 영문 대문자 산화막(Si2H6)·질화/산질화막 특성이나 증착률,
                                # 웨이퍼 간 균일도(Uniformity)에 영향
    'chA_AO_mfc10_setpoint_TN2', #TN2
    'chA_VIR_APC_Setpoint', # Pressure
    'USER RF SET', #Power 기존 recipe랑 다름
    'chA_VIR_Heater_Temp_Set'] #Temperature        
   
    flow=['chA_AI_mfc2_flow_Si2H6', # Si2H6
          'chA_AI_mfc3_flow_N2O', # N2O는 화학식으로 아산화질소(Nitrous Oxide)
          'chA_AI_mfc10_flow_TN2', 
          'chA_AI_Manometer_Pressure',
          'FORWARD POWER', #Power
          'chA_VIR_Heater_Temp'] #Temperature
    
    df_t=df_pecvd[setpoint+flow]
    # 컬럼명 수정
    df_t.columns=['WaferNo','rep_Si2H6','rep_N2O','rep_TN2','rep_Pressure','rep_Power','rep_Temp',
                  'flow_Si2H6','flow_N2O','flow_TN2','flow_Pressure','flow_Power','flow_Temp']
    
    tmean_list=[]
    cmean_list=[]
    unif_list=[]
    for w in df_t['WaferNo']: # 'chA_VIR_Recipe_Name'
        wno=w.split('_')[3]
        tdf=df_waf['Run#'+wno]
        # tdf=df_waf['Run#'+'1']
        cmean=tdf.iloc[:25].mean()
        tmean=tdf.mean()
        tuni=(tdf.max()-tdf.min())/(tdf.max()+tdf.min())*100
        tmean_list.append(tmean) # total 평균
        cmean_list.append(cmean) # center mean(center 평균) 0~24까지
        unif_list.append(tuni)
    df_t['waf_mean']=tmean_list
    df_t['waf_cmean']=cmean_list
    df_t['waf_uniformity']=unif_list
    # df_t(547,16)
    return df_t

'''
df_pecvd,df_waf,df_recipe=load_data()

'''
# %% ANOVA 분산분석
def anova_pro(df_waf,target):
    # pip install scipy
    # from scipy import stats
    # target='Prerun1'
    anovali=[]
    for col in df_waf.columns[3:]:
        f_val,p_val=stats.f_oneway(df_waf[col],df_waf[target]) # Prerun1
        anovali.append([p_val,f_val])
        # 0 컬럼이 p-value(기준인 Prerun1과 해당 Run의 두께 평균에 차이가 없다고 볼 확률)
        # -> 보통 0.05 미만이면 기준(Prerun1)과 통계적으로 유의미한 두께 차이가 발생했다고 해석
        # 1 컬럼이 F-value(두 집단 간 분산(차이)이 집단 내 분산에 비해 얼마나 큰지를 나타내는 값)
        # -> 값이 클수록 기준(Prerun1)에서 두께가 많이 벗어났다는 뜻
        
    df_anova=pd.DataFrame(anovali)
    df_anova.index=df_waf.columns[3:].tolist()
    df_sorted=df_anova.sort_values(by=1)
    return df_sorted

'''
df_sorted=anova_pro(df_waf,'Prerun1')

'''
# %% Cpk
def cpk_pro(df_recipe,diff): # diff는 recipe와 flow(실측치)의 차이
    cols=df_recipe.columns
    li_rep=[x for x in cols if 'rep' in x]
    li_flow=[x for x in cols if 'flow' in x]

    result_group=[]
    for key_rep,df_rep in df_recipe.groupby(li_rep):
        result_group.append(list(key_rep))
        # print(key_rep,len(df_rep))
    
    results=[]
    for sp_col,act_col in zip(li_rep,li_flow):
        # Setpoint가 유효한 행 기준 예시
        sub=df_recipe[['WaferNo',sp_col,act_col]].dropna()
        sp_col_unique=sub[sp_col].unique() # recipe 기준
        print(sp_col_unique)
    # ['rep_Si2H6','rep_N2O','rep_TN2','rep_Pressure','rep_Power','rep_Temp']
        for col_uniq in sp_col_unique:
            sr_t=sub[sub[sp_col]==col_uniq][act_col] # serise
            sr_wf=sub[sub[sp_col]==col_uniq]['WaferNo'] #serise
            if len(sr_wf.unique())==1:
                wf=sr_wf.to_list()[0]
            else:
                wf='multi'
            print(sp_col_unique,len(sr_wf.unique()))
            # 예시 규격폭(항목별 실제 스펙/허용 오차로 번경 필요)
            target=col_uniq
            tol=abs(target)*diff # tol=허용오차 폭
            usl=target+tol # setpoint의 +3%
            lsl=target-tol # setpoint의 -3%
            sr_mean=int(sr_t.mean())
            sr_std=float(f'{sr_t.std(ddof=1):.4f}')
            sr_count=int(sr_t.count())
            def calc_cpk(sr_mean,sr_std,sr_count,usl,lsl):
                if pd.isna(sr_std) or sr_std==0:
                    cpu=0
                    cpl=0
                else:
                    cpu=(usl-sr_mean)/(3*sr_std)
                    cpl=(sr_mean-lsl)/(3*sr_std)
                return float(min(cpu,cpl))
            cpk=calc_cpk(sr_mean,sr_std,sr_count,usl,lsl)
            results.append({
                # "setpoint_tag": sp_col,
                "actual_tag": act_col,
                "target_ref": int(target),
                "WaferNo": wf,
                "lsl": int(lsl),
                "usl": int(usl),
                "mean": sr_mean,
                "std": sr_std,
                "count": sr_count,
                "cpk": float(f'{cpk:.2f}')})
    
    df_cpk=pd.DataFrame(results)
    df_cpk=df_cpk.sort_values(by="cpk",ascending=False)
    print(df_cpk)
    return df_cpk
# %% OLS 최소제곱법
def OLS_pro(df,target):
    # from sklearn.preprocessing import StandardScaler
    scaler=StandardScaler()
    # 1. 실제값 vs 예측값 산점도
    y=df[target] # 실제값
    X=df.drop(['WaferNo',target],axis=1)
    # X 데이터 정규화
    X_scaled=pd.DataFrame(scaler.fit_transform(X),columns=X.columns,index=X.index)
    # df_wafer_setpoint.info()
    # 상수항을 추가하는 이유: R2의 왜곡을 방지
    X_final=sm.add_constant(X_scaled)
    # 3. OLS 모델 학습
    model=sm.OLS(y,X_final)
    results=model.fit()
    y_pred=results.fittedvalues # 예측값
    print(results,type(results))
    dic_X={}
    dic_X['WaferNo']=df['WaferNo'].to_list()
    for col in X.columns:
        dic_X[col]=X[col].to_list()
    df_X=pd.DataFrame(dic_X)
    df_result=pd.DataFrame({'Actual_y': y,'Predicted_y': results.fittedvalues,
                            'diff': (y-results.fittedvalues)/y*100})
    df_result=pd.concat([df_result,df_X],axis=1)
    df_final=df_result.drop_duplicates()
    df_result=df_final.sort_values(by='Actual_y')
    # from statsmodels.stats.outliers_influence import variance_inflation_factor
    vif_data=pd.DataFrame()
    vif_data["feature"]=X_final.columns
    vif_data["VIF"]=[variance_inflation_factor(X_final,i) for i in range(len(X_final.columns))]
    print(vif_data.sort_values(by="VIF",ascending=False))
    # coef_df=results.params.drop('const').sort_values()
    # statsmodels 결과를 데이터프레임으로 변환
    coeff_df=pd.DataFrame({
        "Coefficient": results.params, # 회귀계수: 다른 변수가 고정되어 있을 때,
                                       # 해당 변수가 1단위 증가할 때 타겟(종속변수)이 얼마나 변하는지
        "Std.Error": results.bse, # 표준오차: 추정된 회귀계수(Coefficient) 자체의 불확실성(표준편차)
        "t-value": results.tvalues, # t 통계량: 회귀계수가 0과 얼마나 떨어져 있는지 표준오차 단위로 나타낸 값
        "p-value": results.pvalues}) # 0.05 미만이면 통계적으로 유의미한 영향
    return results.summary(),df_result,coeff_df