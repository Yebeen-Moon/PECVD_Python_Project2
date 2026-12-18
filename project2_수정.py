import pandas as pd
import openpyxl
from scipy import stats
import matplotlib.font_manager as fm
from scipy.interpolate import griddata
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
    'chA_AO_mfc3_setpoint_N2O', # N2O O는 영문 대문자 산화막(Si2H6)·질화/산질화막 특성이나 증착률, 웨이퍼 간 균일도(Uniformity)에 영향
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
        
    df_anova=pd.DataFrame(anovali,columns=['p-value','F-value'])
    df_anova.index=df_waf.columns[3:].tolist()
    df_sorted=df_anova.sort_values(by='F-value')
    return df_sorted

'''
df_sorted=anova_pro(df_waf,'Prerun1')

'''

def plot_run_thickness_bar(df_waf,target_thk=3300.0):
    set_korean_font()
    run_cols=[c for c in df_waf.columns if c not in ["site","x","y"]]
    means=df_waf[run_cols].mean()
    color_map={"Run#3": "#ffb366","Run#7": "#e63946","Run#8": "#e63946"}
    bar_colors=[color_map.get(col,"#4c8bf5") for col in run_cols]
    fig,ax=plt.subplots(figsize=(12,4.8))
    bars=ax.bar(run_cols,means.values,color=bar_colors,edgecolor="black",linewidth=0.8)
    # Target 3300 Å 점선만 표시
    ax.axhline(target_thk,color="red",linestyle="--",linewidth=1.5,label=f"Target 두께 ({target_thk:.0f} Å)")
    for bar,val in zip(bars,means.values):
        ax.text(bar.get_x()+bar.get_width()/2,val+18,f"{val:.0f}",ha="center",va="bottom",
                fontsize=8,fontweight="bold")
        
    ax.set_ylim(means.min()-250,means.max()+280)
    ax.set_xlabel("Wafer ID (Run)",fontsize=10,fontweight="bold")
    ax.set_ylabel("평균 박막 두께 (Å)",fontsize=10,fontweight="bold")
    ax.set_title("Run별 평균 두께 비교",fontsize=12,fontweight="bold")
    plt.xticks(rotation=45)
    ax.grid(axis="y",linestyle=":",alpha=0.5)
    ax.legend(loc="upper right",fontsize=9)
    plt.tight_layout()
    return fig

def plot_anova_dual_chart(df_anova,target_name):
    set_korean_font()
    df_plot=df_anova.sort_values(by="F-value",ascending=True)
    runs=df_plot.index.tolist()
    f_vals=df_plot["F-value"].to_numpy(dtype=float)
    p_vals=df_plot["p-value"].to_numpy(dtype=float)
    fig,ax1=plt.subplots(figsize=(12,5.0))
    # 왼쪽 Y축: p-value 선 그래프 & p=0.05 기준 점선 표시
    ax1.plot(runs,p_vals,color="red",marker="o",markersize=4,linewidth=1.6,label="p-value",zorder=4)
    ax1.axhline(0.05,color="darkred",linestyle=":",linewidth=1.2,label="유의수준(p=0.05)")
    ax1.set_xlabel("Wafer ID(F-통계량 오름차순)",fontsize=10,fontweight="bold")
    ax1.set_ylabel("p-value(유의확률)",fontsize=10,fontweight="bold",color="red")
    ax1.tick_params(axis="y",labelcolor="red")
    ax1.set_ylim(-0.05,1.08)
    plt.xticks(rotation=45)
    ax1.grid(True,linestyle="--",alpha=0.45)
    # 오른쪽 Y축: F-통계량(F-value) 막대 그래프
    ax2=ax1.twinx()
    bars=ax2.bar(runs,f_vals,width=0.55,color="#7ec8e3",edgecolor="black",linewidth=0.9,
                 alpha=0.75,label="F-통계량(F-value)",zorder=2)
    for bar,val in zip(bars,f_vals):
        ax2.text(bar.get_x()+bar.get_width()/2,val+max(f_vals)*0.015,f"{val:.2f}",
                 ha="center",va="bottom",fontsize=8)
    ax2.set_ylabel("F-통계량(F-value)",fontsize=10,fontweight="bold",color="#1f618d")
    ax2.tick_params(axis="y",labelcolor="#1f618d")
    ax2.set_ylim(0,max(f_vals)*1.15 if max(f_vals)>0 else 10)

    handles1,labels1=ax1.get_legend_handles_labels()
    handles2,labels2=ax2.get_legend_handles_labels()
    ax1.legend(handles1+handles2,labels1+labels2,loc="upper center",title="범례",fontsize=9)

    ax1.set_title(f"Target [{target_name}] 대비 Run별 분산분석(ANOVA) 결과",fontsize=12,fontweight="bold")
    plt.tight_layout()
    return fig
# %% 웨이퍼 맵 좌표 표시
import matplotlib.pyplot as plt
import numpy as np

def plot_wafer_site_map(df_waf,wafer_radius=150.0,ring_radii=(50.0,100.0,150.0)):
    set_korean_font()
    fig,ax=plt.subplots(figsize=(7.5,7.5))
    for r in ring_radii:
        ring=plt.Circle((0, 0),r,color="dimgray",fill=False,linestyle="--",linewidth=1.6)
        ax.add_patch(ring)
    ax.scatter(df_waf["x"],df_waf["y"],s=500,color="#2b5c8f",edgecolors="white",linewidths=1.2,zorder=3)
    for _, row in df_waf.iterrows():
        ax.text(row["x"],row["y"],str(int(row["site"])),fontsize=15,color="white",
                ha="center",va="center",fontweight="bold",zorder=4)

    limit=wafer_radius*1.15
    ax.set_xlim(-limit,limit)
    ax.set_ylim(-limit,limit)
    ax.set_aspect("equal")
    ax.set_xlabel("X 좌표")
    ax.set_ylabel("Y 좌표")
    ax.set_title("웨이퍼 측정 포인트 위치(1~49번 Site)")
    ax.grid(True,linestyle=":",alpha=0.5)
    plt.tight_layout()
    return fig
# %% 웨이퍼 Heatmap
def _draw_continuous_wafer_ax(ax,df_waf,target_col,wafer_radius=150.0,ring_radii=(50.0,100.0,150.0),
                              vmin=None,vmax=None,show_colorbar=True,title_fontsize=11):
    x=df_waf["x"].to_numpy(dtype=float)
    y=df_waf["y"].to_numpy(dtype=float)
    z=df_waf[target_col].to_numpy(dtype=float)

    grid_x,grid_y=np.meshgrid(np.linspace(-wafer_radius,wafer_radius,220),np.linspace(-wafer_radius,wafer_radius,220))
    mask=(grid_x**2+grid_y**2)<=(wafer_radius**2)

    grid_z=griddata((x,y),z,(grid_x,grid_y),method="cubic")
    grid_z_lin=griddata((x,y),z,(grid_x,grid_y),method="linear")
    grid_z=np.where(np.isnan(grid_z),grid_z_lin,grid_z)
    grid_z_masked=np.where(mask,grid_z,np.nan)

    if vmin is None:
        vmin=float(np.nanmin(z))
    if vmax is None:
        vmax=float(np.nanmax(z))
    levels=np.linspace(vmin,vmax,32)

    # coolwarm: 낮은 값=파란색, 높은 값=빨간색
    cf=ax.contourf(grid_x,grid_y,grid_z_masked,levels=levels,cmap="coolwarm",vmin=vmin,vmax=vmax,extend="both")
    ax.scatter(x,y,s=14,color="black",alpha=0.45,zorder=3)
    
    for r in ring_radii:
        ring=plt.Circle((0,0),r,color="dimgray",fill=False,linestyle="--",linewidth=1.6,zorder=4)
        ax.add_patch(ring)

    if show_colorbar:
        cbar=plt.colorbar(cf,ax=ax,shrink=0.85)
        cbar.set_label("증착 두께(Thickness)")

    limit=wafer_radius*1.12
    ax.set_xlim(-limit,limit)
    ax.set_ylim(-limit,limit)
    ax.set_aspect("equal")
    ax.set_title(target_col,fontsize=title_fontsize,fontweight="bold")
    return cf

def plot_single_wafer_heatmap(df_waf,target_col="Run#1",wafer_radius=150.0,vmin=None,vmax=None):
    set_korean_font()
    fig,ax=plt.subplots(figsize=(6.8,6.0))
    _draw_continuous_wafer_ax(ax,df_waf,target_col,wafer_radius=wafer_radius,vmin=vmin,vmax=vmax,
                              show_colorbar=True,title_fontsize=12)
    ax.set_xlabel("X 좌표")
    ax.set_ylabel("Y 좌표")
    ax.set_title(f"{target_col} 웨이퍼 Heatmap (파랑: 낮음 / 빨강: 높음)",fontsize=12,fontweight="bold")
    plt.tight_layout()
    return fig

def plot_all_wafer_heatmaps(df_waf,run_cols,wafer_radius=150.0,same_scale=True,cols_per_row=4):
    set_korean_font()
    total=len(run_cols)
    rows=(total+cols_per_row-1)//cols_per_row
    fig,axes=plt.subplots(rows,cols_per_row,figsize=(cols_per_row*4.0,rows*3.8))
    axes_flat=np.array(axes).reshape(-1)

    if same_scale:
        all_vals=df_waf[run_cols].to_numpy(dtype=float)
        vmin,vmax=float(np.nanmin(all_vals)),float(np.nanmax(all_vals))
    else:
        vmin,vmax=None,None

    last_cf=None
    for idx,col in enumerate(run_cols):
        ax=axes_flat[idx]
        last_cf=_draw_continuous_wafer_ax(ax,df_waf,col,wafer_radius=wafer_radius,vmin=vmin,vmax=vmax,
                                          show_colorbar=not same_scale,title_fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(total, len(axes_flat)):
        axes_flat[idx].axis("off")

    if same_scale and last_cf is not None:
        fig.subplots_adjust(right=0.90,wspace=0.2,hspace=0.35)
        cbar_ax=fig.add_axes([0.92,0.15,0.02,0.7])
        cbar=fig.colorbar(last_cf,cax=cbar_ax)
        cbar.set_label("증착 두께(Thickness)")
    else:
        plt.tight_layout()

    return fig
# %% 한글 깨짐 방지
def set_korean_font():
    candidates=["Malgun Gothic","AppleGothic","NanumGothic","Noto Sans CJK KR","Noto Sans KR","Gulim",]
    available={f.name for f in fm.fontManager.ttflist}
    for font_name in candidates:
        if font_name in available:
            plt.rcParams["font.family"]=font_name
            break
    plt.rcParams["axes.unicode_minus"]=False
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
            tol=abs(target)*diff
            usl=target+tol
            lsl=target-tol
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