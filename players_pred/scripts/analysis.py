import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
 
 
df=pd.read_csv('data/raw/players_transfermarkt.csv')

df['market_value']=pd.to_numeric(df["market_value"],errors='coerce')

print("basic info")
print(df.info())
print("head")
print(df.head())

print("market values by postions")
print(df.groupby('position')["market_value"].describe())

print("\n📊 Average Market Value by Nationality (Top 10):")
print(df.groupby("nationality")["market_value"].mean().nlargest(10))

top_players=df.sort_values(by='market_value', ascending=False).head(10)
print("\n🔥 Top 10 Most Valuable Players:")
print(top_players[["name", "position", "club", "market_value"]])

plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x='age',y='market_value',hue='position',palette='coolwarm')
plt.title("age vs market value")
plt.xlabel("Age")
plt.ylabel("market value")
plt.grid(True)
plt.tight_layout()
plt.savefig("data/raw/age_vs_value.png")
plt.show()

plt.figure(figsize=(8,6))
avg_value_pos=df.groupby('position')['market_value'].mean().sort_values(ascending=False)
sns.barplot(x=avg_value_pos.index, y=avg_value_pos.values, palette='viridis')
plt.title("Average Market Value by Position")
plt.xlabel("Position")
plt.ylabel("Average Market Value")  
plt.xticks(rotation=45)
plt.tight_layout()  
plt.savefig("data/raw/avg_value_by_position.png")
plt.show()
plt.figure(figsize=(12,8))

plt.figure(figsize=(12,8))
nationality_by_market_value=df.groupby('nationality')['market_value'].mean().sort_values(ascending=False).head(20)
sns.barplot (x=nationality_by_market_value.index, y=nationality_by_market_value.values, palette='plasma')
plt.title("Average Market Value by Nationality")    
plt.xlabel("nationality")
plt.ylabel("Average Market Value")
plt.xticks(rotation=45)
plt.tight_layout()  
plt.savefig("data/raw/avg_value_by_nationality.png")    
plt.show()
