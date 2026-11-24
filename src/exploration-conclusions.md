# Observations of Data Exploration

After the tasks:

- a histogram of each numeric column,
- biomass against diameter and against height,
- a map of the inspected trees (east against north ), coloured by infested,
- the correlations between the numeric columns of inspected_trees.csv (you need them to read the odds ratios in Task 3),
- each tree and site property for infested and for healthy trees, for example as box plots.

There are problems/risks observed within the data that need to be taken care of before our model can continue. 

## Known Problems

### From Overall Summaries

1. Repeated tree records (rows with same tree id)
2. Missing height_m values
3. Inconsistent aspect names
4. Range too large for diameter (plots will reveal outliers)
5. Apparent high outlier for height (plots will reveal)
6. Missing values for bore_dust
7. Large range for biomass_kg (will observe for outliers)

### From Histograms of Each Numeric Column

1. The histograms of diameter and height in all files show outliers.

### Analysis of Numeric Outlier Values




## Plot Numeric Columns against Biomass of Trees

It is apparent that there are outliers and invalid values among the diameter_cm and height_m columns of the felled_trees.csv file.

Cleaning will require:
- using the relationship height and its most correlated 
- valid data insertion for the rows with invalid data

## Map Inspected Trees

The scatterplot of the infested and non-infested trees clearly shows certain regions with a higher density of infested trees than others.

## Calculate the correlations between each column in the inspected_trees against other columns

The most significant correlations are between the following column pairs:

- North and Altitude
- North and Spruce_Share
- Altitude and Spruce_Share

## Boxplot Infested vs Not for Each Column

The boxplots show clear distinctions of infested vs not for the altitude and water_deficit_m attributes. The height and diameter plots are warped by the outliers and need to be replotted after data cleansing.