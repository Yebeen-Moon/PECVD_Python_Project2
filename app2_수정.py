# run -> configuration per file -> 
# Runner: external terminal
# following directory:......spyder-py3

import streamlit as st
import sys
from streamlit.web import cli as stcli
import project2_수정 as pj2
import numpy as np

import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm
import platform

# OS별 한글 폰트 자동 설정
system_name = platform.system()

if system_name == 'Windows':
    plt.rc('font', family='Malgun Gothic')
elif system_name == 'Darwin':  # macOS
    plt.rc('font', family='AppleGothic')
else:  # Linux (Streamlit Cloud 등)
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
    font_name = fm.FontProperties(fname=font_path).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rc('font', family='NanumGothic')

@st.cache_data
def get_all_dataset():
    with st.spinner('데이터 세트를 구성 중입니다...'):
        df_pecvd,df_waf,df_recipe=pj2.load_data()
        print('ok')
    return df_pecvd,df_waf,df_recipe

df_pecvd,df_waf,df_recipe=get_all_dataset()

# 1. 페이지 설정

st.set_page_config(page_title='letuin',layout='wide')

def main():
    menus=["1. (EDA) 데이터 탐색","2. ANOVA_pro","3. 웨이퍼 맵 좌표",
           "4. 웨이퍼 Heatmap","5. Cpk","6. OLS 최소제곱법"]
    menu=st.sidebar.radio("렛유인",menus)
# %% 1. (EDA) 데이터 탐색
    if menu==menus[0]:
        st.markdown(menu)
        st.subheader("1. PECVD 설비 파라미터 로그 (Depo Step)")
        st.dataframe(df_pecvd)
        st.subheader("2. 웨이퍼 좌표 및 Run별 박막 두께 데이터")
        st.dataframe(df_waf)
        st.subheader("3. 레시피별 Setpoint·Flow 및 두께·Uniformity 요약")
        st.dataframe(df_recipe)
# %% 2. ANOVA_pro        
    elif menu==menus[1]:
        st.markdown(menu)
        st.subheader("1) Run별 평균 박막 두께 비교")
        fig_bar=pj2.plot_run_thickness_bar(df_waf,target_thk=3300.0)
        st.pyplot(fig_bar)
        st.divider()
        st.subheader("2) 기준(Target) 대비 집단 간 평균 차이 검정(ANOVA)")
        run_cols=[c for c in df_waf.columns if c not in ["site","x","y"]]
        target_options=[f"['{c}', {int(df_waf[c].mean())}]" for c in run_cols]
        default_idx=run_cols.index("Prerun1") if "Prerun1" in run_cols else 0
        selected_label=st.radio("Target을 선택하세요:",target_options,index=default_idx,horizontal=True)
        selected_target=run_cols[target_options.index(selected_label)]
        df_anova=pj2.anova_pro(df_waf,selected_target)
        fig_anova=pj2.plot_anova_dual_chart(df_anova,selected_target)
        st.pyplot(fig_anova)
        with st.expander("ANOVA 수치 데이터 표 보기"):
            st.dataframe(df_anova)
# %% 3. 웨이퍼 맵 좌표        
    elif menu==menus[2]:
        st.markdown(menu)
        run_cols=[c for c in df_waf.columns if c not in ['site','x','y']]
        col1,col2=st.columns(2)
        with col1:
            st.subheader("1~49번 포인트 좌표 위치")
            fig_site=pj2.plot_wafer_site_map(df_waf)
            st.pyplot(fig_site)
# %% 웨이퍼 Heatmap    
    elif menu==menus[3]:
        st.markdown(menu)
        run_cols=[c for c in df_waf.columns if c not in ["site","x","y"]]
        view_mode=st.radio("표시 방식 선택",["개별 Run 선택","전체 Run 한 번에 보기"],horizontal=True)
        if view_mode=="개별 Run 선택":
            selected_run=st.selectbox("Run 선택",run_cols,index=0)
            same_scale=st.checkbox("전체 Run 기준 동일 색상 스케일 적용",value=False)
            if same_scale:
                all_vals=df_waf[run_cols].to_numpy(dtype=float)
                vmin,vmax=float(np.nanmin(all_vals)),float(np.nanmax(all_vals))
            else:
                vmin,vmax=None,None
            fig_single=pj2.plot_single_wafer_heatmap(df_waf,target_col=selected_run,vmin=vmin,vmax=vmax)
            st.pyplot(fig_single)
        else:
            same_scale=st.checkbox("모든 Run 동일 색상 범위로 통일해서 비교",value=True)
            fig_all=pj2.plot_all_wafer_heatmaps(df_waf,run_cols=run_cols,same_scale=same_scale,cols_per_row=4)
            st.pyplot(fig_all)
# %% Cpk  
    elif menu==menus[4]:
        st.markdown(menu)
        st.dataframe(pj2.cpk_pro(df_recipe,0.03))
# %% OLS 최소제곱법        
    elif menu==menus[5]:
        st.markdown(menu)
        sel_target=['waf_cmean','waf_mean','waf_uniformity']
        chk_target=st.radio("target을 선택하세요:",sel_target,horizontal=True,index=0)
        chk_run=st.radio("recipe와 flow를 선택하세요:",['recipe','flow'],horizontal=True,index=0)
        cols_recipe=df_recipe.columns[1:7].tolist()+[chk_target]
        cols_flow=df_recipe.columns[7:13].tolist()+[chk_target]
        if chk_run=='recipe':
            cols=cols_recipe
        else:
            cols=cols_flow
        cols=['WaferNo']+cols
        summary,df_result,coef_df=pj2.OLS_pro(df_recipe[cols],chk_target)
        st.dataframe(df_result)
        st.dataframe(coef_df)
        st.write(summary)
# %%     
if __name__=="__main__": # 전체(external terminal) 실행을 했나?
     if st.runtime.exists():
         main()
     else:
         sys.argv=['streamlit',"run",sys.argv[0]]
         sys.exit(stcli.main())
