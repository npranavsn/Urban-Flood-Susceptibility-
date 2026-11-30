// =====================================================================
// Assignment 16 - Bengaluru flood landscape clustering
// Step 1 of 2: Earth Engine Code Editor script (https://code.earthengine.google.com)
// Builds ONE multi-band GeoTIFF (EPSG:32643, 30 m) containing:
//   - clustering inputs : A00..A63, elevation, slope, flow_acc, rain_event, rain_antecedent
//   - post-hoc only     : flood_freq, flood_n, perm_water, dw_built, dw_trees, lst_c
// NoData = -9999.  The Python script (cluster_pipeline.py) reads this file.
// =====================================================================

// ------------------------- CONFIG ------------------------------------
var YEAR = 2022;                 // AlphaEarth analysis year (annual embedding)
var CRS = 'EPSG:32643';          // UTM 43N
var SCALE = 30;                  // output grid (m). 10 m gives ~9x more pixels (very large file)

// Study boundary: upload the BBMP/GBA boundary (from bbmp.gov.in/maps, convert to
// shapefile/GeoJSON) as an Earth Engine asset, then set USE_BOUNDARY_ASSET = true.
var USE_BOUNDARY_ASSET = false;
var BOUNDARY_ASSET = 'users/YOUR_USERNAME/bengaluru_boundary';
var OUTER_BUFFER_M = 0;          // 5000-10000 for a peri-urban buffer; state it in the report
// Fallback (rough bounding box around the city) - NOT an official boundary:
var FALLBACK_AOI = ee.Geometry.Rectangle([77.46, 12.83, 77.78, 13.14]);

// Sentinel-1 flood-mapping settings (tune and justify in the report)
var ORBIT = 'DESCENDING';        // keep the SAME pass in pre and post; check the printed counts
var DIFF_DB = -3;                // post - pre backscatter drop (dB) that counts as inundation
var POST_DB = -15;               // post-event VV must also be below this (dB)
var SLOPE_MAX = 5;               // ignore steep terrain (deg)
var PERM_WATER_OCC = 50;         // JRC occurrence (%) >= this = permanent water, removed

// Documented Bengaluru flood events (dates verified from news / govt situation reports).
// Event 1: heavy rain 4-5 Sep 2022 (Mahadevapura, ORR, Sarjapur Rd).
// Event 2: 18-19 May 2025 (130 mm in <12 h; HSR, Sai Layout, Yelahanka) - PRE-monsoon;
//          drop it if your instructor wants strictly monsoon events.
// Adjust pre/post windows after looking at the scene counts printed in the Console.
var EVENTS = [
  {name: 'Sep2022', date: '2022-09-05',
   preStart: '2022-08-08', preEnd: '2022-08-27',
   postStart: '2022-09-05', postEnd: '2022-09-12'},
  {name: 'May2025', date: '2025-05-19',
   preStart: '2025-04-25', preEnd: '2025-05-12',
   postStart: '2025-05-19', postEnd: '2025-05-26'}
];
// ----------------------------------------------------------------------

// OPTION B (no upload needed): FAO GAUL district "Bangalore Urban" built into Earth Engine.
// It approximates the city (not the exact GBA limit). Say so in your report.
var USE_GAUL_DISTRICT = false;
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM1_NAME', 'Karnataka'))
  .filter(ee.Filter.stringContains('ADM2_NAME', 'Bangalore'));
print('GAUL Bangalore districts found (check the names):', gaul.aggregate_array('ADM2_NAME'));

var aoi = USE_BOUNDARY_ASSET
  ? ee.FeatureCollection(BOUNDARY_ASSET).geometry().dissolve(1)
  : (USE_GAUL_DISTRICT
      ? gaul.filter(ee.Filter.eq('ADM2_NAME', 'Bangalore Urban')).geometry()
      : FALLBACK_AOI);
if (OUTER_BUFFER_M > 0) { aoi = aoi.buffer(OUTER_BUFFER_M); }
Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'Study boundary', true, 0.4);

// Helper: bring a 10 m image to the 30 m grid by AVERAGING (not nearest), so no info is thrown away
function to30(img) {
  return img.reproject({crs: CRS, scale: 10})
            .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 64})
            .reproject({crs: CRS, scale: SCALE});
}

// 1) AlphaEarth embeddings A00..A63
var emb = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01')
  .filterBounds(aoi).mosaic();
var emb30 = to30(emb);

// 2) Terrain (SRTM 30 m) and flow accumulation (HydroSHEDS, ~900 m native!)
var srtm = ee.Image('USGS/SRTMGL1_003');
var elevation = srtm.select('elevation').resample('bilinear').rename('elevation');
var slope = ee.Terrain.slope(srtm).rename('slope');
var flowAcc = ee.Image('WWF/HydroSHEDS/30ACC').select('b1').rename('flow_acc');

// 3) Permanent water (JRC GSW)
var permWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence')
  .unmask(0).gte(PERM_WATER_OCC).rename('perm_water');

// 4) Sentinel-1 flood mapping + CHIRPS rainfall per event
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');
function s1(start, end, orbit) {
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi).filterDate(start, end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.eq('orbitProperties_pass', orbit))
    .select('VV');                       // GRD in Earth Engine is already in dB
}

var floodImgs = [], rainEv = [], rainAnte = [];
EVENTS.forEach(function (ev) {
  ['ASCENDING', 'DESCENDING'].forEach(function (o) {
    print(ev.name + ' ' + o + ' scenes (pre, post):',
          s1(ev.preStart, ev.preEnd, o).size(), s1(ev.postStart, ev.postEnd, o).size());
  });
  var pre = s1(ev.preStart, ev.preEnd, ORBIT).median().focal_median(30, 'circle', 'meters');
  var post = s1(ev.postStart, ev.postEnd, ORBIT).median().focal_median(30, 'circle', 'meters');
  var flood = post.subtract(pre).lt(DIFF_DB)
    .and(post.lt(POST_DB))
    .and(permWater.not())
    .and(slope.lt(SLOPE_MAX))
    .rename('flood');
  floodImgs.push(flood);
  Map.addLayer(flood.selfMask(), {palette: ['0000ff']}, 'Flood ' + ev.name, false);

  var d = ee.Date(ev.date);
  rainEv.push(chirps.filterDate(d.advance(-2, 'day'), d.advance(2, 'day')).sum());   // event rain (4 d)
  rainAnte.push(chirps.filterDate(d.advance(-9, 'day'), d.advance(-2, 'day')).sum()); // antecedent (7 d)
});
var floodCol = ee.ImageCollection(floodImgs);
var floodLab = to30(ee.Image.cat(
  floodCol.mean().rename('flood_freq'),      // fraction of valid events flagged flooded
  floodCol.count().rename('flood_n')));      // number of events with valid data
var rainEvent = ee.ImageCollection(rainEv).mean().rename('rain_event');
var rainAntecedent = ee.ImageCollection(rainAnte).mean().rename('rain_antecedent');

// 5) Post-hoc interpretation layers (NOT used to fit the clusters)
var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01').filterBounds(aoi);
var dwBuilt = to30(dw.select('built').mean().rename('dw_built'));
var dwTrees = to30(dw.select('trees').mean().rename('dw_trees'));

function maskL8(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 3).eq(0).and(qa.bitwiseAnd(1 << 4).eq(0));
  return img.updateMask(clear);
}
var lst = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01').filterBounds(aoi)
  .map(maskL8)
  .map(function (i) {
    return i.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('lst_c');
  }).median();

// 6) Assemble and export
var BANDS = [];
for (var i = 0; i < 64; i++) { BANDS.push('A' + (i < 10 ? '0' + i : i)); }
BANDS = BANDS.concat(['elevation', 'slope', 'flow_acc', 'rain_event', 'rain_antecedent',
                      'flood_freq', 'flood_n', 'perm_water', 'dw_built', 'dw_trees', 'lst_c']);

var stack = emb30
  .addBands(elevation).addBands(slope).addBands(flowAcc)
  .addBands(rainEvent).addBands(rainAntecedent)
  .addBands(floodLab)
  .addBands(permWater.unmask(0))
  .addBands(dwBuilt).addBands(dwTrees).addBands(lst)
  .select(BANDS)
  .toFloat().clip(aoi).unmask(-9999);

print('Bands in export:', stack.bandNames());

Export.image.toDrive({
  image: stack,
  description: 'bengaluru_flood_stack_' + YEAR,
  folder: 'GEE_Assignment16',
  fileNamePrefix: 'bengaluru_flood_stack_' + YEAR,
  region: aoi.bounds(),
  crs: CRS,
  scale: SCALE,
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF'
});
// Click "Run" in the Tasks tab, then download the .tif from Google Drive.
