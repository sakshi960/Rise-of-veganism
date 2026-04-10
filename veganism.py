
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
Importing the dataset

veganus=pd.read_csv(r'C:/Users/user/Documents/Data Science/Group/Datafiniti_Vegetarian_and_Vegan_Restaurants.csv')
Checking the columns

veganus.columns
Index(['id', 'dateAdded', 'dateUpdated', 'address', 'categories',
       'primaryCategories', 'city', 'claimed', 'country', 'cuisines',
       'descriptions.dateSeen', 'descriptions.sourceURLs',
       'descriptions.value', 'facebookPageURL', 'features.key',
       'features.value', 'hours.day', 'hours.dept', 'hours.hour', 'imageURLs',
       'isClosed', 'keys', 'languagesSpoken', 'latitude', 'longitude',
       'menuPageURL', 'menus.amountMax', 'menus.amountMin', 'menus.category',
       'menus.currency', 'menus.dateSeen', 'menus.description', 'menus.name',
       'menus.sourceURLs', 'name', 'paymentTypes', 'phones', 'postalCode',
       'priceRangeCurrency', 'priceRangeMin', 'priceRangeMax', 'province',
       'sic', 'sourceURLs', 'twitter', 'websites', 'yearOpened'],
      dtype='object')
Checking the shape

veganus.shape
(10000, 47)
Checking the first five rows

veganus.head()
id	dateAdded	dateUpdated	address	categories	primaryCategories	city	claimed	country	cuisines	...	postalCode	priceRangeCurrency	priceRangeMin	priceRangeMax	province	sic	sourceURLs	twitter	websites	yearOpened
0	AVwd3yXEkufWRAb59-sH	2016-04-22T02:47:48Z	2018-09-10T21:00:49Z	1045 San Pablo Ave	Restaurant,Asian/Pacific,Cafe,Vegetarian / Veg...	Accommodation & Food Services	Albany	NaN	US	Thai,Asian/Pacific,Vegetarian	...	94706	NaN	NaN	NaN	CA	NaN	https://foursquare.com/v/potala-organic-cafe/4...	NaN	http://www.potala.us/,http://potala.us	NaN
1	AVwd3yXEkufWRAb59-sH	2016-04-22T02:47:48Z	2018-09-10T21:00:49Z	1045 San Pablo Ave	Restaurant,Asian/Pacific,Cafe,Vegetarian / Veg...	Accommodation & Food Services	Albany	NaN	US	Thai,Asian/Pacific,Vegetarian	...	94706	NaN	NaN	NaN	CA	NaN	https://foursquare.com/v/potala-organic-cafe/4...	NaN	http://www.potala.us/,http://potala.us	NaN
2	AVwd3yXEkufWRAb59-sH	2016-04-22T02:47:48Z	2018-09-10T21:00:49Z	1045 San Pablo Ave	Restaurant,Asian/Pacific,Cafe,Vegetarian / Veg...	Accommodation & Food Services	Albany	NaN	US	Thai,Asian/Pacific,Vegetarian	...	94706	NaN	NaN	NaN	CA	NaN	https://foursquare.com/v/potala-organic-cafe/4...	NaN	http://www.potala.us/,http://potala.us	NaN
3	AVwd3yXEkufWRAb59-sH	2016-04-22T02:47:48Z	2018-09-10T21:00:49Z	1045 San Pablo Ave	Restaurant,Asian/Pacific,Cafe,Vegetarian / Veg...	Accommodation & Food Services	Albany	NaN	US	Thai,Asian/Pacific,Vegetarian	...	94706	NaN	NaN	NaN	CA	NaN	https://foursquare.com/v/potala-organic-cafe/4...	NaN	http://www.potala.us/,http://potala.us	NaN
4	AVwd3yXEkufWRAb59-sH	2016-04-22T02:47:48Z	2018-09-10T21:00:49Z	1045 San Pablo Ave	Restaurant,Asian/Pacific,Cafe,Vegetarian / Veg...	Accommodation & Food Services	Albany	NaN	US	Thai,Asian/Pacific,Vegetarian	...	94706	NaN	NaN	NaN	CA	NaN	https://foursquare.com/v/potala-organic-cafe/4...	NaN	http://www.potala.us/,http://potala.us	NaN
5 rows × 47 columns

Checking the datatype and constraints

veganus.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 10000 entries, 0 to 9999
Data columns (total 47 columns):
 #   Column                   Non-Null Count  Dtype  
---  ------                   --------------  -----  
 0   id                       10000 non-null  object 
 1   dateAdded                10000 non-null  object 
 2   dateUpdated              10000 non-null  object 
 3   address                  10000 non-null  object 
 4   categories               10000 non-null  object 
 5   primaryCategories        10000 non-null  object 
 6   city                     10000 non-null  object 
 7   claimed                  689 non-null    object 
 8   country                  10000 non-null  object 
 9   cuisines                 10000 non-null  object 
 10  descriptions.dateSeen    0 non-null      float64
 11  descriptions.sourceURLs  0 non-null      float64
 12  descriptions.value       0 non-null      float64
 13  facebookPageURL          937 non-null    object 
 14  features.key             0 non-null      float64
 15  features.value           0 non-null      float64
 16  hours.day                0 non-null      float64
 17  hours.dept               0 non-null      float64
 18  hours.hour               0 non-null      float64
 19  imageURLs                5134 non-null   object 
 20  isClosed                 37 non-null     object 
 21  keys                     10000 non-null  object 
 22  languagesSpoken          0 non-null      float64
 23  latitude                 10000 non-null  float64
 24  longitude                10000 non-null  float64
 25  menuPageURL              10000 non-null  object 
 26  menus.amountMax          10000 non-null  float64
 27  menus.amountMin          10000 non-null  float64
 28  menus.category           5930 non-null   object 
 29  menus.currency           9947 non-null   object 
 30  menus.dateSeen           10000 non-null  object 
 31  menus.description        3987 non-null   object 
 32  menus.name               10000 non-null  object 
 33  menus.sourceURLs         10000 non-null  object 
 34  name                     10000 non-null  object 
 35  paymentTypes             3873 non-null   object 
 36  phones                   10000 non-null  object 
 37  postalCode               10000 non-null  object 
 38  priceRangeCurrency       6327 non-null   object 
 39  priceRangeMin            6327 non-null   float64
 40  priceRangeMax            6327 non-null   float64
 41  province                 10000 non-null  object 
 42  sic                      140 non-null    float64
 43  sourceURLs               10000 non-null  object 
 44  twitter                  1958 non-null   object 
 45  websites                 8183 non-null   object 
 46  yearOpened               91 non-null     float64
dtypes: float64(17), object(30)
memory usage: 3.6+ MB
Creating a dataframe Veganus with the below mentioned columns

veganus=veganus[['name','menus.category','city','cuisines','postalCode','province','priceRangeMax','latitude','longitude']].copy()
Checking the first five rows of Veganus

veganus.head()
name	menus.category	city	cuisines	postalCode	province	priceRangeMax	latitude	longitude
0	Potala Organic Cafe	NaN	Albany	Thai,Asian/Pacific,Vegetarian	94706	CA	NaN	37.885131	-122.297013
1	Potala Organic Cafe	NaN	Albany	Thai,Asian/Pacific,Vegetarian	94706	CA	NaN	37.885131	-122.297013
2	Potala Organic Cafe	NaN	Albany	Thai,Asian/Pacific,Vegetarian	94706	CA	NaN	37.885131	-122.297013
3	Potala Organic Cafe	NaN	Albany	Thai,Asian/Pacific,Vegetarian	94706	CA	NaN	37.885131	-122.297013
4	Potala Organic Cafe	NaN	Albany	Thai,Asian/Pacific,Vegetarian	94706	CA	NaN	37.885131	-122.297013
Filtering only the Vegan specified restaurants and sorting the maximum price

veganus=veganus[veganus['cuisines'].str.contains("Vegan") == True]
veganus.priceRangeMax=veganus.priceRangeMax.fillna(np.mean(veganus.priceRangeMax))
Checking the first five rows

veganus.head()
name	menus.category	city	cuisines	postalCode	province	priceRangeMax	latitude	longitude	title
76	Liquiteria	Side Salads	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
78	Liquiteria	Cold Pressed Juice	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
80	Liquiteria	Baked Goods	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
82	Liquiteria	Snacks	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
83	Liquiteria	Breakfast	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
Counting the number of Vegan restuarants present in each city

vegan_city=veganus['city'].value_counts().head(20)
vegan_city
New York            730
Brooklyn            460
Portland            308
Pittsburgh          217
Chicago             188
Seattle             149
Beverly Hills       141
Richmond            128
Evanston            106
Salt Lake City       90
Austin               88
Warren               71
Long Island City     69
San Diego            57
Concord              50
Neenah               47
Tahoe City           42
Asbury Park          42
Berkeley             42
Houston              39
Name: city, dtype: int64
Plotting a pie chart of the same

plt.figure(figsize=(10,10))
vegan_city.plot.pie()
<AxesSubplot:ylabel='city'>

Plotting a bar chart using Pandas

vegan_city.plot(kind='bar', figsize=(12,6))
<AxesSubplot:>

Plotting a barchart using Matplotlib

vegan_city.plot(kind='bar', figsize=(12,6))
plt.xlabel("Cities", labelpad=14)
plt.ylabel("Count of Vegan Restauranst", labelpad=14)
plt.title("Number of Vegan Restaurants across the US", y=1.02);

Creating a new column Title with restaurant name, it's city and province

veganus['title']=veganus['name']+', '+veganus['city']+', '+veganus['province']
veganus.head()
name	menus.category	city	cuisines	postalCode	province	priceRangeMax	latitude	longitude	title
76	Liquiteria	Side Salads	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
77	Liquiteria	NaN	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
78	Liquiteria	Cold Pressed Juice	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
79	Liquiteria	NaN	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
80	Liquiteria	Baked Goods	New York	Local/Organic,Vegan Restaurants,Smoothies and ...	10011	NY	25.0	40.74056	-74.00171	Liquiteria, New York, NY
Visualizing vegan restuarants across the USA using Plotly

import plotly.graph_objects as go
col='rgb(0,255,0)'
fig=go.Figure(data=go.Scattergeo(
lon=veganus['longitude'],
lat=veganus['latitude'],
text=veganus['title'],
mode='markers',
marker=dict(size=5,color=col,opacity=0.7)
))

fig.update_layout(
        title = 'Restaurants with vegan options across USA',
        geo_scope='usa',
    )
fig.show()
Sorting the empty category column

vegan_category=veganus['menus.category'].fillna(method='ffill')
vegan_category_dict=vegan_category.value_counts().head(19).sort_values(ascending=False).to_dict()
Plotting a piechart of the category of vegan food served in Restaurants

plt.figure(figsize=(10,10))
plt.pie(vegan_category_dict.values(), labels=vegan_category_dict.keys(),autopct='%1.1f%%')
plt.show()

Sorting the Restaurant based on maximum price range

veganus.priceRangeMax.value_counts()
restaurant=veganus.name.value_counts().head(20)
veganus.groupby('name')['priceRangeMax'].mean().sort_values(ascending=False)
name
Siena Tavern                            55.000000
Peacefood Cafe                          40.000000
Sun In Bloom                            40.000000
Dos Amigos Burritos                     40.000000
Fadi's Mediterranean Grill              40.000000
Grindcore House                         40.000000
Imperial                                40.000000
Jyoti Bihanga                           40.000000
Oasis Mediterranean Cuisine             40.000000
Zada Janes Corner Cafe                  40.000000
Pita Jungle                             40.000000
Six Penn Kitchen                        40.000000
Souplantation                           40.000000
At the Table                            40.000000
Tallulah's                              40.000000
Taste of the Himalayas                  40.000000
The Butcher's Daughter                  40.000000
Wayward Vegan Cafe                      40.000000
Veggie Galaxy                           40.000000
Tu-Lu's Gluten-Free Bakery              40.000000
V Spot                                  40.000000
Urth Caffe                              40.000000
Stony Ridge Uncommon Kitchen            36.394533
Clementine Bakery                       36.394533
Delicious Cafe                          36.394533
Vegetarian Restaurant by Hakin          36.394533
Jamba Juice                             36.394533
fonuts                                  36.394533
Mu Shu Asian Grill                      36.394533
Smooch Cafe                             36.394533
Loving Hut                              36.394533
Lan Cafe                                36.394533
The Wellness Cafe                       36.394533
The Mill Coffee House                   36.394533
LuAnne's Wild Ginger All-Asian Vegan    36.394533
Frappe 'n Wrap                          36.394533
Lemon Cuisine of India                  36.394533
Dilliwala Indian Kitchen                30.000000
Mudspot                                 25.000000
Onigilly                                25.000000
Siam Paragon                            25.000000
Cactus Grill                            25.000000
Liquiteria                              25.000000
Name: priceRangeMax, dtype: float64
Plotting a bar chart of the above using Seaborn

plt.figure(figsize=(12,6))
sns.barplot(veganus.name,veganus.priceRangeMax)
plt.xticks(rotation=90)
plt.show()
C:\Users\user\anaconda3\lib\site-packages\seaborn\_decorators.py:36: FutureWarning:

Pass the following variables as keyword args: x, y. From version 0.12, the only valid positional argument will be `data`, and passing other arguments without an explicit keyword will result in an error or misinterpretation.

