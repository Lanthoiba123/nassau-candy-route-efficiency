import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Nassau Candy Shipping Route Efficiency", layout="wide")

# 1. Load & Preprocess Data
@st.cache_data
def load_data():
    df = pd.read_csv("Nassau Candy Distributor.csv")
    df.columns = df.columns.str.strip()
    for col in ['Product Name', 'State/Province', 'Region', 'Ship Mode']:
        df[col] = df[col].str.strip()

    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y', errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d-%m-%Y', errors='coerce')
    df = df.dropna(subset=['Order Date', 'Ship Date']).copy()

    df['Shipping Lead Time'] = (df['Ship Date'] - df['Order Date']).dt.days
    df = df[df['Shipping Lead Time'] >= 0].copy()

    product_to_factory = {
        'Wonka Bar - Nutty Crunch Surprise': "Lot's O' Nuts",
        'Wonka Bar - Fudge Mallows': "Lot's O' Nuts",
        'Wonka Bar -Scrumdiddlyumptious': "Lot's O' Nuts",
        'Wonka Bar - Milk Chocolate': "Wicked Choccy's",
        'Wonka Bar - Triple Dazzle Caramel': "Wicked Choccy's",
        'Laffy Taffy': 'Sugar Shack',
        'SweeTARTS': 'Sugar Shack',
        'Nerds': 'Sugar Shack',
        'Fun Dip': 'Sugar Shack',
        'Fizzy Lifting Drinks': 'Sugar Shack',
        'Everlasting Gobstopper': 'Secret Factory',
        'Hair Toffee': 'The Other Factory',
        'Lickable Wallpaper': 'Secret Factory',
        'Wonka Gum': 'Secret Factory',
        'Kazookles': 'The Other Factory'
    }

    factory_coords = {
        "Lot's O' Nuts": (32.881893, -111.768036),
        "Wicked Choccy's": (32.076176, -81.088371),
        "Sugar Shack": (48.11914, -96.18115),
        "Secret Factory": (41.446333, -90.565487),
        "The Other Factory": (35.1175, -89.971107)
    }

    df['Factory'] = df['Product Name'].map(product_to_factory)
    df['Factory_Lat'] = df['Factory'].map(lambda x: factory_coords[x][0])
    df['Factory_Lon'] = df['Factory'].map(lambda x: factory_coords[x][1])
    df['Route'] = df['Factory'] + " → " + df['State/Province']
    return df

df = load_data()

# US State Name to 2-Letter Code for Choropleth Map
us_state_to_abbrev = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"
}

# --- SIDEBAR FILTERS (Required User Capabilities) ---
st.sidebar.header("Dashboard Filters")

min_date, max_date = df['Order Date'].min().date(), df['Order Date'].max().date()
date_range = st.sidebar.date_input("Order Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

regions = sorted(df['Region'].unique())
selected_regions = st.sidebar.multiselect("Select Region(s)", regions, default=regions)

states = sorted(df[df['Region'].isin(selected_regions)]['State/Province'].unique())
selected_states = st.sidebar.multiselect("Select State(s) (Optional)", states, default=[])

ship_modes = sorted(df['Ship Mode'].unique())
selected_modes = st.sidebar.multiselect("Select Ship Mode(s)", ship_modes, default=ship_modes)

default_thresh = int(df['Shipping Lead Time'].quantile(0.75))
lead_threshold = st.sidebar.slider(
    "Delay Threshold (Days)",
    min_value=int(df['Shipping Lead Time'].min()),
    max_value=int(df['Shipping Lead Time'].max()),
    value=default_thresh
)

# Apply Filters
filtered_df = df[
    (df['Region'].isin(selected_regions)) &
    (df['Ship Mode'].isin(selected_modes))
]
if len(date_range) == 2:
    filtered_df = filtered_df[
        (filtered_df['Order Date'].dt.date >= date_range[0]) &
        (filtered_df['Order Date'].dt.date <= date_range[1])
    ]
if selected_states:
    filtered_df = filtered_df[filtered_df['State/Province'].isin(selected_states)]

filtered_df = filtered_df.copy()
filtered_df['Is_Delayed'] = (filtered_df['Shipping Lead Time'] > lead_threshold).astype(int)

# --- HEADER & TOP KPIs ---
st.title("🍬 Nassau Candy Distributor: Shipping Route Efficiency Dashboard")
st.markdown("Factory-to-Customer Logistics Performance, Bottleneck Detection & Ship Mode Analytics")

if filtered_df.empty:
    st.warning("No shipment records match the selected filters. Adjust the sidebar filters.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Shipments", f"{len(filtered_df):,}")
col2.metric("Average Lead Time", f"{filtered_df['Shipping Lead Time'].mean():.1f} days")
col3.metric("Delay Frequency", f"{filtered_df['Is_Delayed'].mean() * 100:.1f}%")
col4.metric("Active Routes", f"{filtered_df['Route'].nunique()}")

# Route Aggregation
route_df = filtered_df.groupby(['Factory', 'State/Province', 'Region', 'Route']).agg(
    Route_Volume=('Order ID', 'count'),
    Avg_Lead_Time=('Shipping Lead Time', 'mean'),
    Lead_Time_Variability=('Shipping Lead Time', 'std'),
    Delay_Frequency_Pct=('Is_Delayed', lambda x: round(x.mean() * 100, 2))
).reset_index()
route_df['Lead_Time_Variability'] = route_df['Lead_Time_Variability'].fillna(0)

min_lt, max_lt = route_df['Avg_Lead_Time'].min(), route_df['Avg_Lead_Time'].max()
route_df['Route_Efficiency_Score'] = round(
    100 * (1 - (route_df['Avg_Lead_Time'] - min_lt) / (max_lt - min_lt + 1e-9)), 2
)

# --- MODULE 1: ROUTE EFFICIENCY OVERVIEW ---
st.header("1. Route Efficiency Overview")
c1, c2 = st.columns(2)

with c1:
    st.subheader("Top 10 Most Efficient Routes (Fastest)")
    top10 = route_df.sort_values(by='Avg_Lead_Time', ascending=True).head(10)
    st.dataframe(top10[['Route', 'Region', 'Route_Volume', 'Avg_Lead_Time', 'Delay_Frequency_Pct', 'Route_Efficiency_Score']], use_container_width=True)

with c2:
    st.subheader("Bottom 10 Least Efficient Routes (Bottlenecks)")
    bottom10 = route_df.sort_values(by='Avg_Lead_Time', ascending=False).head(10)
    st.dataframe(bottom10[['Route', 'Region', 'Route_Volume', 'Avg_Lead_Time', 'Delay_Frequency_Pct', 'Route_Efficiency_Score']], use_container_width=True)

fig_routes = px.bar(
    bottom10, x='Avg_Lead_Time', y='Route', orientation='h',
    color='Delay_Frequency_Pct', color_continuous_scale='Reds',
    title="Slowest 10 Routes by Average Lead Time & Delay Frequency (%)"
)
fig_routes.update_layout(yaxis={'categoryorder': 'total ascending'})
st.plotly_chart(fig_routes, use_container_width=True)

# --- MODULE 2: GEOGRAPHIC SHIPPING MAP ---
st.header("2. Geographic Shipping Map & Regional Bottlenecks")
m1, m2 = st.columns([3, 2])

with m1:
    state_agg = filtered_df.groupby('State/Province').agg(
        Avg_Lead_Time=('Shipping Lead Time', 'mean'),
        Total_Shipments=('Order ID', 'count'),
        Delay_Rate=('Is_Delayed', lambda x: round(x.mean() * 100, 1))
    ).reset_index()
    state_agg['State_Code'] = state_agg['State/Province'].map(us_state_to_abbrev)
    us_only = state_agg.dropna(subset=['State_Code'])

    fig_map = px.choropleth(
        us_only, locations='State_Code', locationmode='USA-states',
        color='Avg_Lead_Time', scope='usa', color_continuous_scale='YlOrRd',
        hover_name='State/Province',
        hover_data={'Total_Shipments': True, 'Delay_Rate': True, 'Avg_Lead_Time': ':.1f'},
        title="US Heatmap: Average Shipping Lead Time by Destination State"
    )
    st.plotly_chart(fig_map, use_container_width=True)

with m2:
    reg_agg = filtered_df.groupby('Region').agg(
        Total_Shipments=('Order ID', 'count'),
        Avg_Lead_Time=('Shipping Lead Time', 'mean'),
        Delay_Rate=('Is_Delayed', lambda x: round(x.mean() * 100, 1))
    ).reset_index()
    fig_reg = px.scatter(
        reg_agg, x='Total_Shipments', y='Avg_Lead_Time', size='Delay_Rate', color='Region',
        text='Region', title="Regional Bottlenecks (Volume vs. Lead Time)"
    )
    fig_reg.update_traces(textposition='top center')
    st.plotly_chart(fig_reg, use_container_width=True)

# --- MODULE 3: SHIP MODE COMPARISON ---
st.header("3. Ship Mode Performance Comparison")
mode_agg = filtered_df.groupby('Ship Mode').agg(
    Total_Shipments=('Order ID', 'count'),
    Avg_Lead_Time=('Shipping Lead Time', 'mean'),
    Lead_Time_Variability=('Shipping Lead Time', 'std'),
    Delay_Frequency_Pct=('Is_Delayed', lambda x: round(x.mean() * 100, 2)),
    Avg_Gross_Profit=('Gross Profit', 'mean')
).reset_index()

sm1, sm2 = st.columns(2)
with sm1:
    fig_mode = px.bar(
        mode_agg, x='Ship Mode', y='Avg_Lead_Time', color='Ship Mode',
        text_auto='.1f', title="Average Lead Time by Ship Mode"
    )
    st.plotly_chart(fig_mode, use_container_width=True)
with sm2:
    fig_box = px.box(
        filtered_df, x='Ship Mode', y='Shipping Lead Time', color='Ship Mode',
        title="Lead Time Spread & Variability by Ship Mode"
    )
    st.plotly_chart(fig_box, use_container_width=True)

# --- MODULE 4: ROUTE DRILL-DOWN ---
st.header("4. Route Drill-Down & Order-Level Timelines")
selected_route = st.selectbox("Select a Route to Inspect:", sorted(filtered_df['Route'].unique()))
drill_df = filtered_df[filtered_df['Route'] == selected_route].sort_values(by='Order Date')

fig_timeline = px.scatter(
    drill_df, x='Order Date', y='Shipping Lead Time', color='Ship Mode',
    size='Units', hover_data=['Order ID', 'City', 'Product Name', 'Sales'],
    title=f"Order-Level Shipment Timeline: {selected_route}"
)
fig_timeline.add_hline(y=lead_threshold, line_dash="dash", line_color="red", annotation_text="Delay Threshold")
st.plotly_chart(fig_timeline, use_container_width=True)

st.dataframe(
    drill_df[['Order ID', 'Order Date', 'Ship Date', 'City', 'Product Name', 'Ship Mode', 'Units', 'Sales', 'Shipping Lead Time']],
    use_container_width=True
)
