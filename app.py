"""VORTEX — 3D Point Cloud Intelligence Studio. Synthetic demo + CSV analysis."""
import io
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="VORTEX | Spatial Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stApp {font-family:'DM Sans',sans-serif;color:#eaf5ff}
.stApp {background:radial-gradient(ellipse at 85% -20%,#172d46 0%,transparent 43%),#090f1d}
[data-testid="stSidebar"] {background:#0c1424 !important;border-right:1px solid #26364a}
[data-testid="stSidebar"] * {color:#eaf5ff !important}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {color:#b9cbdb !important}
[data-testid="stSidebar"] .stRadio label {padding:9px 11px;border-radius:9px;margin:3px 0;background:transparent}
[data-testid="stSidebar"] .stRadio label:has(input:checked) {background:#193b47 !important;border:1px solid #387f85}
[data-testid="stSidebar"] .stRadio label:has(input:checked) * {color:#72f5e8 !important}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1550px;padding-top:1.3rem;padding-bottom:3rem}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif !important;letter-spacing:-.035em}
h1 {font-size:2.3rem !important}
[data-testid="stMetric"] {background:#111d2e;border:1px solid #27394e;border-radius:13px;padding:14px 16px}
[data-testid="stMetricLabel"] * {color:#a5bdcd !important}
[data-testid="stMetricValue"] * {color:#f1faff !important;font-family:'Space Grotesk',sans-serif}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-color:#2a3a50 !important}
.stButton button,.stDownloadButton button {background:#18323e;color:#8dfaf0 !important;border:1px solid #357c7c;border-radius:9px;font-weight:700}
.stButton button:hover,.stDownloadButton button:hover {background:#24535b;color:white !important}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,textarea {background:#152238 !important;border:1px solid #38506a !important;color:#f0faff !important}
[data-baseweb="select"] *,[data-baseweb="input"] *,textarea {color:#f0faff !important}
[role="listbox"], [role="option"] {background:#152238 !important;color:#f0faff !important}
.stTabs [data-baseweb="tab-list"] {gap:12px}
.stTabs [data-baseweb="tab"] {color:#bdcddd;background:#142035;border-radius:8px;padding:9px 16px}
.stTabs [aria-selected="true"] {background:#244753;color:#81f7ed !important}
[data-testid="stFileUploader"] {background:#121e30;border:1px dashed #4d687d;border-radius:12px;padding:12px}
[data-testid="stAlert"] {background:#132c37 !important;color:#eaf5ff !important;border:1px solid #336778}
[data-testid="stAlert"] * {color:#eaf5ff !important}
.kicker {font-size:.75rem;letter-spacing:.2em;font-weight:800;color:#64f3e5;margin:0 0 8px}
.brand {font-family:'Space Grotesk';font-size:2rem;font-weight:800;letter-spacing:.12em;color:#f3fcff}
.brand span {color:#68f2e5}
.side-note {color:#96afc1;font-size:.82rem;line-height:1.65}
.hero {background:linear-gradient(110deg,#111e31 0%,#152a3e 70%,#102d38 100%);border:1px solid #2b4a5c;border-radius:16px;padding:22px 25px;margin-bottom:16px}
.hero h1 {margin:0;font-size:2.2rem}
.hero p {margin:8px 0 0;color:#aac3d3;font-size:.96rem}
.tag {display:inline-block;border:1px solid #2e797d;background:#123a40;color:#80f6e9;padding:5px 10px;border-radius:6px;font-size:.72rem;letter-spacing:.1em;font-weight:700;margin-bottom:10px}
.panel-heading {font-size:.78rem;color:#7deee4;letter-spacing:.13em;font-weight:800;text-transform:uppercase;margin:12px 0 4px}
.small {color:#9eb4c6;font-size:.86rem}
.footer {margin-top:28px;padding-top:15px;border-top:1px solid #25354a;color:#8da7b8;font-size:.78rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

COLORS = ['#57e7db','#a68dff','#ffb76c','#6ca9ff','#f274a6','#b2f080','#ffdd6d','#b68ef2','#f58d77']

@st.cache_data(show_spinner=False)
def demo_cloud(shape: str, count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if shape == 'Multi-object scan':
        centers = np.array([[-3,-1,0],[2,2,1],[0,-3,3],[3,-2,-2]],float)
        groups = rng.integers(0,len(centers),count)
        scales = np.array([[.7,.5,1.1],[.6,.9,.6],[.85,.5,.65],[.6,.7,.8]])
        xyz = centers[groups] + rng.normal(size=(count,3))*scales[groups]
    elif shape == 'Helical structure':
        t = rng.uniform(0,5*np.pi,count)
        r = 2.2 + rng.normal(0,.12,count)
        xyz = np.column_stack((r*np.cos(t),r*np.sin(t),.42*t-3.3)) + rng.normal(0,.13,(count,3))
    elif shape == 'Urban LiDAR scene':
        groups = rng.choice(4,count,p=[.35,.25,.2,.2])
        xyz = np.zeros((count,3))
        for g,(cx,cy,h) in enumerate([(-3,-2,2),(3,1,4),(-1,3,6),(4,-3,3)]):
            ix = groups==g
            n = ix.sum()
            xyz[ix,0] = rng.uniform(cx-1,cx+1,n)
            xyz[ix,1] = rng.uniform(cy-1,cy+1,n)
            xyz[ix,2] = rng.uniform(0,h,n)
    else: # Torus
        a,b = rng.uniform(0,2*np.pi,(2,count))
        xyz = np.column_stack(((3+.85*np.cos(b))*np.cos(a),(3+.85*np.cos(b))*np.sin(a),.85*np.sin(b)))
        xyz += rng.normal(0,.09,(count,3))
    noise_n = max(1,int(count*.045))
    noise = rng.uniform(-6,6,(noise_n,3))
    xyz[:noise_n] = noise
    return pd.DataFrame(xyz,columns=['x','y','z'])

def prepare_csv(file):
    df = pd.read_csv(file)
    normalized = {str(c).strip().lower():c for c in df.columns}
    if not all(c in normalized for c in ['x','y','z']):
        raise ValueError('CSV must contain x, y and z columns (case-insensitive).')
    out = df[[normalized['x'],normalized['y'],normalized['z']]].copy()
    out.columns = ['x','y','z']
    for c in ['x','y','z']:
        out[c] = pd.to_numeric(out[c],errors='coerce')
    out = out.replace([np.inf,-np.inf],np.nan).dropna()
    if len(out)<15:
        raise ValueError('At least 15 valid points are required.')
    if len(out)>15000:
        raise ValueError('Upload at most 15,000 valid points for interactive performance.')
    return out.reset_index(drop=True)

@st.cache_data(show_spinner=False)
def analyze(df: pd.DataFrame, eps: float, min_samples: int):
    coords = df[['x','y','z']].to_numpy(float)
    scaled = StandardScaler().fit_transform(coords)
    labels = DBSCAN(eps=eps,min_samples=min_samples).fit_predict(scaled)
    nn = NearestNeighbors(n_neighbors=2).fit(scaled)
    distances = nn.kneighbors(scaled)[0][:,1]
    result = df.copy()
    result['cluster'] = labels
    result['nearest_neighbor_distance'] = distances
    return result

def plot_cloud(df, mode, point_size, opacity):
    fig=go.Figure()
    if mode=='Cluster':
        groups = sorted(df.cluster.unique(),key=lambda v:(v==-1,v))
        for g in groups:
            part=df[df.cluster==g]
            color='#ff697e' if g==-1 else COLORS[int(g)%len(COLORS)]
            fig.add_trace(go.Scatter3d(x=part.x,y=part.y,z=part.z,mode='markers',name='Outliers' if g==-1 else f'Cluster {g}',marker=dict(size=point_size,color=color,opacity=opacity),hovertemplate='X %{x:.2f}<br>Y %{y:.2f}<br>Z %{z:.2f}<extra></extra>'))
    elif mode=='Elevation':
        fig.add_trace(go.Scatter3d(x=df.x,y=df.y,z=df.z,mode='markers',marker=dict(size=point_size,color=df.z,colorscale=[[0,'#244ea2'],[.45,'#5ce4e0'],[1,'#f6d36d']],opacity=opacity,colorbar=dict(title='Z',thickness=10)),name='Elevation'))
    else:
        fig.add_trace(go.Scatter3d(x=df.x,y=df.y,z=df.z,mode='markers',marker=dict(size=point_size,color=df.nearest_neighbor_distance,colorscale='Plasma',opacity=opacity,colorbar=dict(title='NN distance',thickness=10)),name='NN distance'))
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0d1727',plot_bgcolor='#0d1727',font=dict(color='#bcd0e2'),margin=dict(l=0,r=0,t=5,b=0),height=570,legend=dict(orientation='h',y=-.03,x=0,bgcolor='rgba(0,0,0,0)'),scene=dict(bgcolor='#0d1727',xaxis=dict(backgroundcolor='#0d1727',gridcolor='#2b3c51',showbackground=True,zerolinecolor='#3b5166',title='X'),yaxis=dict(backgroundcolor='#0d1727',gridcolor='#2b3c51',showbackground=True,zerolinecolor='#3b5166',title='Y'),zaxis=dict(backgroundcolor='#0d1727',gridcolor='#2b3c51',showbackground=True,zerolinecolor='#3b5166',title='Z'),aspectmode='data'))
    return fig

def chart_layout(fig,height=320):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#111d2e',plot_bgcolor='#111d2e',font=dict(color='#bcd0e2'),height=height,margin=dict(l=18,r=18,t=26,b=24),xaxis=dict(gridcolor='#26384c'),yaxis=dict(gridcolor='#26384c'))
    return fig

with st.sidebar:
    st.markdown('<div class="brand">VOR<span>TEX</span> ◈</div><div class="side-note">SPATIAL INTELLIGENCE / 023</div>',unsafe_allow_html=True)
    st.markdown('---')
    page=st.radio('WORKSPACE', ['◈  Spatial Observatory','⬡  Cluster Analysis','⌁  Geometry Lab','▤  Data & Export'],label_visibility='visible')
    st.markdown('---')
    st.markdown('<div class="panel-heading">Scan configuration</div>',unsafe_allow_html=True)
    uploaded=st.file_uploader('Import XYZ point cloud',type=['csv'],help='CSV with x, y, z columns')
    if uploaded is None:
        shape=st.selectbox('Demo scan', ['Multi-object scan','Helical structure','Urban LiDAR scene','Torus surface'])
        count=st.slider('Points',300,5000,1800,100)
        seed=st.number_input('Random seed',min_value=1,max_value=9999,value=23)
        raw=demo_cloud(shape,count,int(seed))
        source=f'SYNTHETIC · {shape.upper()}'
    else:
        try:
            raw=prepare_csv(uploaded)
        except Exception as exc:
            st.error(str(exc))
            st.stop()
        source='USER CSV · LOCAL ANALYSIS'
    eps=st.slider('DBSCAN neighbourhood (scaled)',0.10,1.50,0.32,0.02)
    min_samples=st.slider('Minimum cluster points',3,30,9)
    st.markdown('<div class="side-note">DBSCAN uses standardized X, Y and Z coordinates. Adjust epsilon to change cluster density.</div>',unsafe_allow_html=True)
    st.markdown('---')
    st.markdown('<div class="side-note">◉ LOCAL PROCESSING<br>Demo imagery is synthetic. Uploaded files remain in this Streamlit session.</div>',unsafe_allow_html=True)

with st.spinner('Processing spatial scan…'):
    df=analyze(raw,eps,min_samples)
coords=df[['x','y','z']].to_numpy()
cluster_count=len(set(df.cluster))-int(-1 in set(df.cluster))
outlier_count=int((df.cluster==-1).sum())
span=np.ptp(coords,axis=0)
centroid=coords.mean(axis=0)

st.markdown(f'<div class="hero"><div class="tag">◉ SCAN ONLINE &nbsp; / &nbsp; DAY 23</div><h1>{"Spatial Observatory" if "Observatory" in page else page.split("  ",1)[-1]}</h1><p>VORTEX / Interactive 3D intelligence &nbsp; · &nbsp; {source} &nbsp; · &nbsp; Rotate, isolate, investigate.</p></div>',unsafe_allow_html=True)

if 'Observatory' in page:
    a,b,c,d=st.columns(4)
    a.metric('POINTS SCANNED',f'{len(df):,}')
    b.metric('CLUSTERS FOUND',str(cluster_count))
    c.metric('UNASSIGNED POINTS',f'{outlier_count:,}',f'{outlier_count/len(df):.1%} of scan',delta_color='off')
    d.metric('SPATIAL EXTENT',f'{np.linalg.norm(span):.2f}',help='Diagonal of the axis-aligned bounding box, in input coordinate units')
    left,right=st.columns([3.2,1.15],gap='medium')
    with left:
        st.markdown('<div class="panel-heading">01 / Live spatial viewport</div>',unsafe_allow_html=True)
        st.caption('Drag to rotate · scroll to zoom · hover to inspect individual points')
        p1,p2,p3=st.columns([1.2,1,1])
        mode=p1.selectbox('Colour mapping',['Cluster','Elevation','Nearest-neighbour distance'])
        size=p2.slider('Point size',1,7,3)
        opacity=p3.slider('Opacity',0.2,1.0,0.82,0.1)
        st.plotly_chart(plot_cloud(df,mode,size,opacity),use_container_width=True,config={'displaylogo':False})
    with right:
        st.markdown('<div class="panel-heading">02 / Scan diagnostics</div>',unsafe_allow_html=True)
        st.metric('X RANGE',f'{span[0]:.2f}')
        st.metric('Y RANGE',f'{span[1]:.2f}')
        st.metric('Z RANGE',f'{span[2]:.2f}')
        st.markdown('**Cluster composition**')
        comp=df.cluster.value_counts().rename_axis('cluster').reset_index(name='points')
        comp['name']=comp.cluster.map(lambda v:'Outliers' if v==-1 else f'Cluster {v}')
        fig=go.Figure(go.Bar(x=comp.points,y=comp.name,orientation='h',marker_color=['#ff697e' if v==-1 else COLORS[int(v)%len(COLORS)] for v in comp.cluster]))
        st.plotly_chart(chart_layout(fig,300),use_container_width=True,config={'displaylogo':False})
    st.markdown('<div class="panel-heading">03 / Scan interpretation</div>',unsafe_allow_html=True)
    st.info(f'DBSCAN identified {cluster_count} spatial clusters and {outlier_count} unassigned points. Unassigned points are density-based outliers, not necessarily sensor errors or physical hazards.')

elif 'Cluster Analysis' in page:
    a,b,c=st.columns(3)
    a.metric('DENSITY CLUSTERS',cluster_count)
    b.metric('OUTLIER RATIO',f'{outlier_count/len(df):.1%}')
    c.metric('MEAN NEAREST NEIGHBOUR',f'{df.nearest_neighbor_distance.mean():.3f}')
    l,r=st.columns([1.7,1],gap='medium')
    with l:
        st.markdown('<div class="panel-heading">Cluster segmentation / 3D</div>',unsafe_allow_html=True)
        st.plotly_chart(plot_cloud(df,'Cluster',3,.83),use_container_width=True,config={'displaylogo':False})
    with r:
        st.markdown('<div class="panel-heading">Cluster registry</div>',unsafe_allow_html=True)
        summary=df.groupby('cluster').agg(points=('x','size'),mean_x=('x','mean'),mean_y=('y','mean'),mean_z=('z','mean')).reset_index()
        summary['cluster']=summary.cluster.map(lambda x:'Outliers' if x==-1 else f'Cluster {x}')
        st.dataframe(summary,use_container_width=True,hide_index=True,height=350)
        st.download_button('↓ Export cluster summary',summary.to_csv(index=False).encode(),'vortex_cluster_summary.csv','text/csv',use_container_width=True)
    st.markdown('<div class="panel-heading">Density profile / standardized coordinates</div>',unsafe_allow_html=True)
    fig=go.Figure(go.Histogram(x=df.nearest_neighbor_distance,nbinsx=45,marker_color='#61e9dc'))
    fig.update_layout(xaxis_title='Distance to nearest neighbour',yaxis_title='Point count')
    st.plotly_chart(chart_layout(fig),use_container_width=True,config={'displaylogo':False})

elif 'Geometry Lab' in page:
    a,b,c=st.columns(3)
    a.metric('CENTROID X',f'{centroid[0]:.3f}')
    b.metric('CENTROID Y',f'{centroid[1]:.3f}')
    c.metric('CENTROID Z',f'{centroid[2]:.3f}')
    l,r=st.columns([1.5,1],gap='medium')
    with l:
        st.markdown('<div class="panel-heading">Spatial geometry / elevation map</div>',unsafe_allow_html=True)
        st.plotly_chart(plot_cloud(df,'Elevation',3,.8),use_container_width=True,config={'displaylogo':False})
    with r:
        st.markdown('<div class="panel-heading">Axis-aligned bounding box</div>',unsafe_allow_html=True)
        geometry=pd.DataFrame({'Axis':['X','Y','Z'],'Minimum':coords.min(axis=0),'Maximum':coords.max(axis=0),'Span':span,'Centroid':centroid})
        st.dataframe(geometry,use_container_width=True,hide_index=True)
        st.markdown('**Geometry notes**')
        st.write('The bounding box uses the minimum and maximum coordinates on each axis. Its diagonal is measured in the units of your input data.')
        st.write('Nearest-neighbour distances and DBSCAN use standardized coordinates to avoid one axis dominating due to scale.')
    st.markdown('<div class="panel-heading">Axis distributions</div>',unsafe_allow_html=True)
    fig=go.Figure()
    for i,axis in enumerate(['x','y','z']):
        fig.add_trace(go.Histogram(x=df[axis],name=axis.upper(),opacity=.6,marker_color=COLORS[i],nbinsx=45))
    fig.update_layout(barmode='overlay',xaxis_title='Coordinate value',yaxis_title='Points')
    st.plotly_chart(chart_layout(fig),use_container_width=True,config={'displaylogo':False})

else:
    st.markdown('<div class="panel-heading">Dataset registry / scored point cloud</div>',unsafe_allow_html=True)
    st.write('Import a CSV containing numeric **x, y, z** columns using the left sidebar. Uploaded data is processed in-memory.')
    st.dataframe(df.head(300),use_container_width=True,hide_index=True,height=330)
    l,r=st.columns(2)
    with l:
        st.download_button('↓ Download scored point cloud CSV',df.to_csv(index=False).encode(),'vortex_scored_point_cloud.csv','text/csv',use_container_width=True)
    with r:
        report={'project':'VORTEX / Day 23','source':source,'point_count':len(df),'clusters':cluster_count,'unassigned_points':outlier_count,'outlier_fraction':outlier_count/len(df),'bounding_box_diagonal':float(np.linalg.norm(span)),'centroid':centroid.tolist(),'dbscan_eps_standardized':eps,'dbscan_min_samples':min_samples,'note':'Synthetic demo or user-supplied CSV; DBSCAN outliers are not confirmed hazards.'}
        st.download_button('↓ Download JSON analysis report',json.dumps(report,indent=2).encode(),'vortex_scan_report.json','application/json',use_container_width=True)
    st.markdown('<div class="panel-heading">CSV input specification</div>',unsafe_allow_html=True)
    st.code('x,y,z\n1.2,0.5,3.4\n2.1,0.8,3.1\n...',language='text')
    st.caption('The ellipsis illustrates additional rows and is not a valid numeric record.')

st.markdown('<div class="footer">VORTEX / DAY 23 OF 60 &nbsp; · &nbsp; SPATIAL COMPUTING LAB &nbsp; · &nbsp; Unsupervised clusters are exploratory, not ground-truth object labels.</div>',unsafe_allow_html=True)
