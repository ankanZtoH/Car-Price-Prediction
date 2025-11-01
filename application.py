from flask import Flask, render_template
import pandas as pd
import numpy as np

car = pd.read_csv('Cleaned_Car_data.csv')
app = Flask(__name__)

@app.route('/')
def home():

    companies = sorted(car['company'].unique())
    names = sorted(car['name'].unique())
    years = sorted(car['year'].unique(), reverse=True)
    fuel_types = car['fuel_type'].unique()  
    return render_template('index.html', companies=companies, names=names, years=years, fuel_types=fuel_types   )



if __name__ == '__main__':
    app.run(debug=True)
    
