# ECG_Analysis_Base
Analysis Script and Data Viewer for general SKIIN Pod csv using Plotly.

EVT5/DVT1 1.0 and 2.0 and above only

You will need to install the amplitude modulation library by unzipping that folder and using the python prompt in that
location, 'pip install .' (don't forget the period)

Run Plots.py to start. The prompt will ask for a folder location containing your csv files
from the SKIIN app or DevTool app. If there are multiple files, any files that begin
with the exact same title are combined together. The analysis will take about 2min for 
each 5min of data, and then will output 3 html files named with the csv title and then _plots, _templates, or _metrics


The plots file has the raw and filtered ECG, Accel, and Temperature data

The Templates file has the beat templates (purple curves), PSD, Heart Rate graph, Breathing Rate Graph

The Metrics files has the % Useable HR, SNR, SQIs etc.

TODO: Clean up and comment, separate file into functions, general refactor

TODO: Document outlining each metric
