from .run import *
import matplotlib.pyplot as plt

def chart(obj,title,name,kind='bar'):
    fig,ax=plt.subplots(figsize=(8,4))
    if kind=='map':
        ax.imshow(obj,aspect='auto',cmap='Blues',interpolation='nearest')
        ax.set(xlabel='Phim phổ biến',ylabel='Người dùng')
    else:
        obj.plot(ax=ax,kind=kind,color=['#086788','#ef8354','#269c88','#52489c'] if isinstance(obj,pd.DataFrame) else '#086788',rot=35 if kind=='bar' else 0)
        ax.grid(axis='y',alpha=.2)
    ax.set_title(title,loc='left',fontweight='bold',pad=12)
    fig.tight_layout()
    fig.savefig(R/(name+'.png'),dpi=300,bbox_inches='tight')
    plt.show()
    plt.close(fig)

def eda():
    d=pd.read_csv(D/'ratings.csv')
    m=pd.read_csv(D/'movies.csv')
    print(d.describe(),d.isna().sum(), 'Trùng:',d.duplicated(['userId','movieId']).sum())
    print('Phim có điểm:',d.movieId.nunique(),'Độ thưa:',1-len(d)/(d.userId.nunique()*len(m)))
    chart(d.rating.value_counts().sort_index(),'Số lượt theo mức điểm','01_ratings')
    chart(d.groupby('userId').size().sort_values(ascending=False).reset_index(drop=True),'Số đánh giá theo thứ hạng người dùng','02_users','line')
    freq=d.movieId.value_counts()
    chart(freq.reset_index(drop=True),'Số đánh giá theo thứ hạng phim','03_movies','line')
    chart(freq.head(10).rename(index=m.set_index('movieId').title.to_dict()).sort_values(),'10 phim có nhiều đánh giá nhất','04_top','barh')
    chart(m.genres.str.split('|').explode().value_counts().sort_values(),'Số phim theo thể loại','05_genre','barh')
    chart(d.pivot(index='userId',columns='movieId',values='rating').loc[:50,freq.index[:80]].fillna(0),'50 người dùng đầu × 80 phim phổ biến • trắng là chưa đánh giá','06_matrix','map')
    chart(pd.to_datetime(d.timestamp,unit='s',utc=True).dt.year.value_counts().sort_index(),'Lượt đánh giá theo năm UTC','07_time')
def gridplot():
    t=pd.concat([pd.read_csv(R/f'grid_{a}.csv') for a in 'UI'])
    chart(t.pivot(index='K',columns='model',values='RMSE'),'Validation • sai số theo K','08_k','line')
    chart(pd.read_csv(R/'alpha.csv').set_index('alpha').RMSE,'Validation • RMSE theo trọng số User','09_alpha','line')
def report():
    t=pd.read_csv(R/'test_metrics.csv').set_index('model')
    chart(t[['MAE','RMSE']].dropna(),'Test • sai số dự đoán, thấp hơn tốt hơn','10_error')
    chart(t[['P10','R10','NDCG10']].dropna(),'Test • Top 10 trên tập ứng viên lấy mẫu','11_rank')
