Analysis scripts for gamma/alpha/evoked analyses during inward drifting concentric circles stimulus

Data were pre-processed using Fieldtrip and an in-house custom pipeline. Please reach out if you would like more information about this pipeline, as we cannot support open-access sharing at this time. The analysis scripts below only require a virtual electrode timeseries from the peak region within a visual cortex mask (this can be achieved through Fieldtrip, MNE-Python, Brainstorm or custom software).

Mixed longitudinal dataset analysis:

* Evoked (M100) response: evoked\_analysis.py
* Low and high gamma envelope and peak gamma frequency: tfr\_multitaper\_gamma.py
* Alpha suppression, baseline and peak frequency: tfr\_multitaper\_alpha.py
* Connectivity: connectivity\_analysis\_permute\_corrected.m

Cross-sectional analysis:

* Evoked (M100) response: evoked\_analysis\_cross\_sectional.py
* Low and high gamma envelope and peak gamma frequency: tfr\_multitaper\_gamma\_cross\_sectional.py
* Alpha suppression, baseline and peak frequency: tfr\_multitaper\_alpha\_cross\_sectional.py
* Connectivity: connectivity\_analysis\_cross\_sectional.m (Needs path to NBS software)

