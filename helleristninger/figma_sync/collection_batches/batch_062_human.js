// Idempotent component-set batch append for 42:17 (collection)
// Category: human | Set ID: 28:10388 | Batch: batch_062_human

const SET_ID = "28:10388";
const SECTION_ID = "42:17";
const ITEMS = [{"figure_id": "hr_1fbc4a217f7e_006", "variant_name": "Property 1=hr_1fbc4a217f7e_006_anthropomorph_SE_Tova_Tanum_Tanum_455_1", "description": "Tova Tanum / Tanum 455:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_130240 | 58.7584,11.3049 | CC BY 4.0", "d": "M 3.0 0.0 L 1.8 1.2 L 0.0 6.0 L 0.6 8.4 L 3.0 10.7 L 5.4 10.7 L 7.2 9.6 L 10.7 9.0 L 17.3 5.4 L 25.7 4.8 L 26.3 5.4 L 28.7 5.4 L 34.0 9.6 L 34.0 11.9 L 32.8 13.1 L 29.3 14.3 L 29.3 14.9 L 31.6 14.9 L 34.6 13.7 L 35.8 16.1 L 35.8 20.3 L 35.2 20.9 L 30.4 20.9 L 29.9 20.3 L 29.3 20.9 L 25.1 20.9 L 19.1 23.9 L 11.9 32.8 L 10.7 36.4 L 9.6 37.0 L 7.8 40.6 L 6.6 46.6 L 5.4 49.0 L 4.8 57.3 L 6.0 59.7 L 6.0 63.3 L 7.2 64.5 L 7.2 66.3 L 10.7 72.8 L 13.1 75.2 L 15.5 76.4 L 16.7 78.2 L 19.7 80.0 L 20.3 78.8 L 12.5 71.6 L 11.3 68.7 L 10.1 68.1 L 10.1 66.9 L 8.4 64.5 L 7.8 57.9 L 7.2 57.3 L 7.8 48.4 L 10.1 44.2 L 10.7 39.4 L 11.9 38.8 L 11.9 37.6 L 14.9 34.0 L 14.9 32.8 L 16.1 32.2 L 16.7 29.9 L 20.3 26.3 L 24.5 23.9 L 26.3 23.9 L 28.7 22.7 L 34.6 22.7 L 35.2 23.3 L 34.0 33.4 L 35.2 35.8 L 35.2 39.4 L 35.8 40.0 L 34.6 47.8 L 35.2 48.4 L 35.8 47.8 L 37.6 40.6 L 37.0 40.0 L 37.6 16.7 L 35.2 10.1 L 32.8 6.6 L 29.9 4.2 L 23.3 3.0 L 22.7 3.6 L 14.3 4.8 L 7.8 8.4 L 3.0 8.4 L 1.8 6.0 L 1.8 4.2 L 4.2 0.0 Z"}, {"figure_id": "hr_3a62b0fb3daf_005", "variant_name": "Property 1=hr_3a62b0fb3daf_005_anthropomorph_SE_Fossum_Tanum_Tanum_255_1", "description": "Fossum Tanum / Tanum 255:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_114161 | 58.7242,11.3838 | CC BY 4.0", "d": "M 28.3 0.0 L 18.5 0.0 L 14.8 4.9 L 14.8 32.0 L 12.3 39.4 L 12.3 45.5 L 9.8 50.5 L 11.1 68.9 L 2.5 72.6 L 0.0 76.3 L 1.2 78.8 L 4.9 80.0 L 19.7 76.3 L 28.3 67.7 L 32.0 60.3 L 33.2 48.0 L 34.5 46.8 L 34.5 38.2 L 35.7 36.9 L 35.7 28.3 L 36.9 27.1 L 36.9 11.1 L 35.7 7.4 Z M 25.8 2.5 L 33.2 9.8 L 34.5 14.8 L 30.8 52.9 L 29.5 54.2 L 29.5 59.1 L 25.8 65.2 L 16.0 75.1 L 13.5 75.1 L 12.3 73.8 L 13.5 70.2 L 12.3 51.7 L 14.8 48.0 L 17.2 32.0 L 18.5 30.8 L 18.5 6.2 L 20.9 2.5 Z"}, {"figure_id": "hr_e37ace2eac8b_009", "variant_name": "Property 1=hr_e37ace2eac8b_009_anthropomorph_SE_Tegneby_Tanum_Tanum_48_1", "description": "Tegneby Tanum / Tanum 48:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_109756 | 58.6882,11.3409 | CC BY 4.0", "d": "M 19.4 0.0 L 13.7 0.0 L 8.0 5.7 L 8.0 9.1 L 12.6 14.9 L 12.6 19.4 L 8.0 20.6 L 6.9 24.0 L 4.6 25.1 L 4.6 34.3 L 1.1 45.7 L 1.1 52.6 L 0.0 53.7 L 2.3 59.4 L 2.3 68.6 L 3.4 69.7 L 3.4 74.3 L 8.0 80.0 L 19.4 80.0 L 22.9 74.3 L 20.6 70.9 L 13.7 70.9 L 12.6 69.7 L 12.6 66.3 L 10.3 64.0 L 10.3 53.7 L 11.4 52.6 L 17.1 52.6 L 25.1 64.0 L 30.9 69.7 L 34.3 69.7 L 36.6 67.4 L 35.4 61.7 L 26.3 49.1 L 26.3 32.0 L 28.6 29.7 L 28.6 26.3 L 22.9 17.1 L 22.9 13.7 L 26.3 11.4 L 26.3 5.7 L 24.0 2.3 Z"}, {"figure_id": "hr_1cda7aa03f9b_008", "variant_name": "Property 1=hr_1cda7aa03f9b_008_anthropomorph_SE_Rorby_Klev_Tossene_Tossene_4_1", "description": "R\u00f6rby Klev Tossene / Tossene 4:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_110592 | 58.4572,11.3386 | CC BY 4.0", "d": "M 26.5 1.7 L 24.8 1.7 L 24.8 3.9 L 29.2 8.8 L 30.9 13.2 L 30.3 16.6 L 27.6 21.0 L 26.5 21.0 L 21.5 18.2 L 10.5 14.9 L 7.2 12.1 L 7.2 7.7 L 9.4 3.9 L 11.0 4.4 L 9.9 7.7 L 10.5 8.3 L 12.1 8.3 L 13.2 7.2 L 14.3 5.0 L 14.3 2.2 L 13.2 0.6 L 8.8 0.0 L 5.5 5.5 L 4.4 9.4 L 4.4 12.7 L 6.6 15.4 L 11.6 17.7 L 19.3 19.9 L 23.7 22.1 L 27.0 24.8 L 27.0 26.5 L 19.3 44.1 L 17.7 50.8 L 12.7 62.9 L 6.6 71.7 L 2.2 76.1 L 0.0 77.2 L 0.0 80.0 L 4.4 77.8 L 8.8 73.4 L 12.1 69.0 L 15.4 62.3 L 17.1 60.7 L 21.0 50.2 L 21.5 46.9 L 28.1 30.9 L 28.1 29.2 L 33.1 18.8 L 34.2 14.3 L 33.1 9.9 L 29.2 3.9 Z"}, {"figure_id": "hr_79307613fc62_006", "variant_name": "Property 1=hr_79307613fc62_006_anthropomorph_SE_Tegneby_Tanum_Tanum_48_1", "description": "Tegneby Tanum / Tanum 48:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_133638 | 58.6882,11.3409 | CC BY 4.0", "d": "M 9.3 0.0 L 4.7 2.3 L 1.6 5.4 L 0.0 9.3 L 0.8 17.1 L 3.9 26.4 L 7.8 34.2 L 8.5 38.8 L 10.1 41.9 L 10.1 45.0 L 13.2 52.8 L 13.2 55.1 L 18.6 67.6 L 19.4 71.5 L 22.5 77.7 L 24.9 80.0 L 30.3 80.0 L 35.0 78.4 L 33.4 77.7 L 34.2 74.6 L 37.3 75.3 L 36.5 77.7 L 38.1 76.9 L 40.4 73.0 L 40.4 70.7 L 41.9 69.1 L 41.9 67.6 L 43.5 66.8 L 43.5 62.9 L 45.0 57.5 L 45.0 43.5 L 44.3 42.7 L 42.7 32.6 L 34.2 14.0 L 25.6 3.1 L 17.9 0.0 Z M 38.8 62.9 L 39.6 62.1 L 42.7 62.1 L 43.5 62.9 L 42.7 66.0 L 39.6 66.8 L 38.8 66.0 Z"}, {"figure_id": "hr_3eb91779cf9b_014", "variant_name": "Property 1=hr_3eb91779cf9b_014_anthropomorph_SE_Sodra_Odsmal_Kville_Kville_169_1", "description": "S\u00f6dra \u00d6dsm\u00e5l Kville / Kville 169:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_115097 | 58.5419,11.3250 | CC BY 4.0", "d": "M 23.8 0.0 L 16.6 0.0 L 8.6 2.9 L 5.0 6.5 L 2.9 11.5 L 2.9 15.9 L 3.6 16.6 L 3.6 20.2 L 2.9 20.9 L 3.6 46.8 L 2.9 47.6 L 2.9 51.2 L 1.4 54.1 L 1.4 59.8 L 0.0 62.7 L 0.0 67.7 L 2.2 70.6 L 2.2 75.0 L 3.6 76.4 L 8.6 77.1 L 15.9 80.0 L 19.5 79.3 L 24.5 75.7 L 25.2 68.5 L 25.9 67.7 L 25.9 62.7 L 26.7 62.0 L 26.7 49.7 L 25.2 47.6 L 25.2 44.7 L 25.9 44.0 L 26.7 35.3 L 27.4 34.6 L 27.4 31.0 L 26.7 30.3 L 27.4 14.4 L 25.2 13.0 L 26.7 4.3 L 25.2 0.7 Z M 22.3 2.2 L 23.8 3.6 L 22.3 15.9 L 23.8 17.3 L 23.8 26.7 L 25.2 31.0 L 24.5 37.5 L 23.1 41.8 L 23.1 48.3 L 24.5 49.7 L 24.5 57.7 L 25.2 59.8 L 23.1 64.9 L 23.8 69.2 L 22.3 72.1 L 22.3 75.0 L 19.5 77.1 L 15.9 77.8 L 9.4 75.0 L 5.8 75.0 L 4.3 73.5 L 4.3 69.2 L 2.9 65.6 L 2.9 62.7 L 4.3 60.5 L 4.3 53.3 L 5.0 52.6 L 5.8 43.2 L 6.5 42.5 L 5.8 33.2 L 5.0 32.4 L 5.0 21.6 L 6.5 18.7 L 5.8 18.0 L 5.8 10.8 L 6.5 8.6 L 10.1 5.0 L 18.0 2.2 Z"}, {"figure_id": "hr_1cda7aa03f9b_006", "variant_name": "Property 1=hr_1cda7aa03f9b_006_anthropomorph_SE_Rorby_Klev_Tossene_Tossene_4_1", "description": "R\u00f6rby Klev Tossene / Tossene 4:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_110592 | 58.4572,11.3386 | CC BY 4.0", "d": "M 50.7 0.0 L 48.5 0.6 L 49.6 15.2 L 50.7 19.7 L 50.1 29.3 L 46.8 37.2 L 44.5 45.1 L 34.9 63.7 L 28.7 71.0 L 24.8 73.2 L 19.7 74.9 L 13.0 75.5 L 12.4 76.1 L 7.3 76.1 L 6.8 75.5 L 7.3 73.2 L 10.1 69.9 L 15.8 60.3 L 20.8 46.8 L 22.0 42.3 L 22.0 36.1 L 23.1 33.2 L 23.1 29.9 L 24.2 25.4 L 24.2 20.8 L 24.8 20.3 L 24.2 16.3 L 22.5 15.8 L 22.0 16.3 L 22.0 22.0 L 21.4 22.5 L 21.4 26.5 L 20.3 30.4 L 19.7 37.7 L 19.2 38.3 L 19.2 41.1 L 16.9 50.1 L 15.8 51.8 L 13.0 60.3 L 3.9 73.8 L 0.0 77.2 L 0.0 80.0 L 14.6 79.4 L 22.5 77.2 L 25.4 77.2 L 31.5 73.8 L 37.2 66.5 L 41.1 58.0 L 43.4 54.6 L 46.2 46.2 L 47.9 43.9 L 53.5 25.9 L 53.5 14.6 L 53.0 14.1 L 52.4 6.8 L 51.8 6.2 L 52.4 3.9 Z"}, {"figure_id": "hr_efc7a5affe26_006", "variant_name": "Property 1=hr_efc7a5affe26_006_anthropomorph_SE_Torp_Tossene_Tossene_116_2", "description": "Torp Tossene / Tossene 116:2 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_127510 | 58.4471,11.3731 | CC BY 4.0", "d": "M 40.8 3.3 L 35.9 3.3 L 31.0 0.0 L 19.6 3.3 L 11.4 11.4 L 9.8 16.3 L 14.7 29.4 L 14.7 35.9 L 11.4 40.8 L 9.8 49.0 L 6.5 50.6 L 6.5 55.5 L 0.0 71.8 L 0.0 76.7 L 3.3 76.7 L 4.9 80.0 L 16.3 80.0 L 24.5 68.6 L 31.0 52.2 L 35.9 50.6 L 37.6 44.1 L 44.1 37.6 L 50.6 26.1 L 49.0 14.7 Z"}, {"figure_id": "hr_eb63c5fa2240_010", "variant_name": "Property 1=hr_eb63c5fa2240_010_anthropomorph_SE_Varlos_Tanum_Tanum_273_1", "description": "Varl\u00f6s Tanum / Tanum 273:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_114177 | 58.7304,11.3962 | CC BY 4.0", "d": "M 9.3 5.6 L 10.7 12.1 L 11.6 13.5 L 13.0 19.1 L 13.0 21.4 L 13.5 21.9 L 14.0 27.9 L 14.4 28.4 L 14.4 35.3 L 14.0 35.8 L 13.5 42.8 L 13.0 43.3 L 13.0 47.9 L 15.3 56.7 L 18.1 62.3 L 25.1 71.6 L 26.0 74.4 L 27.9 75.8 L 32.6 75.8 L 33.5 75.3 L 34.0 74.0 L 32.6 72.1 L 30.2 71.6 L 28.8 70.7 L 25.6 60.9 L 20.5 39.1 L 19.5 28.4 L 17.7 21.9 L 17.2 17.2 L 14.4 9.3 L 14.0 6.0 L 12.1 1.4 L 10.2 0.0 L 8.4 0.0 L 7.9 3.7 Z M 0.0 65.1 L 1.4 70.2 L 3.7 74.4 L 3.7 78.6 L 5.6 79.5 L 8.8 79.1 L 11.6 80.0 L 13.5 78.1 L 12.6 76.7 L 9.3 75.8 L 8.4 74.9 L 4.7 60.0 L 3.3 58.1 L 1.4 58.1 L 0.0 60.5 Z"}, {"figure_id": "hr_4f506cbda916_002", "variant_name": "Property 1=hr_4f506cbda916_002_anthropomorph_NO_Vehammaren_1_3a", "description": "Vehammaren 1:3a (NO) | anthropomorph | Unknown / Unverified Chronology | shfa:shfa_134256 | 61.8267,5.3132 | CC BY 4.0", "d": "M 10.8 0.0 L 13.3 17.5 L 12.8 27.0 L 11.8 30.3 L 5.5 37.2 L 2.3 43.3 L 0.3 50.5 L 0.0 58.5 L 0.8 65.0 L 2.0 69.8 L 4.0 73.3 L 6.0 74.8 L 9.8 75.8 L 12.8 78.5 L 17.2 80.0 L 19.8 79.3 L 20.3 78.8 L 19.8 77.8 L 18.0 76.0 L 16.0 75.0 L 10.3 73.3 L 7.5 71.8 L 4.0 66.5 L 3.5 64.5 L 3.5 56.8 L 6.0 46.5 L 9.8 39.0 L 16.0 31.3 L 17.2 26.3 L 17.2 16.8 L 14.5 1.0 L 13.5 0.3 Z"}, {"figure_id": "hr_7555ec6587dc_006", "variant_name": "Property 1=hr_7555ec6587dc_006_anthropomorph_SE_Fossum_Tanum_Tanum_255_1", "description": "Fossum Tanum / Tanum 255:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_114158 | 58.7242,11.3838 | CC BY 4.0", "d": "M 2.1 0.0 L 0.0 1.6 L 0.5 8.4 L 1.6 9.5 L 4.2 9.5 L 5.8 8.4 L 9.5 8.4 L 11.6 8.9 L 17.4 12.1 L 24.2 13.7 L 26.3 14.7 L 28.4 16.8 L 28.4 21.6 L 28.9 22.1 L 28.4 26.8 L 26.8 30.5 L 24.7 32.6 L 18.4 36.8 L 12.6 42.1 L 8.9 46.8 L 6.8 52.1 L 2.1 59.5 L 1.6 61.1 L 2.1 73.7 L 0.5 76.3 L 0.5 78.4 L 1.6 80.0 L 6.3 80.0 L 7.4 78.9 L 6.3 77.4 L 5.3 73.2 L 5.3 66.3 L 4.7 65.8 L 5.3 60.0 L 7.4 56.8 L 12.6 45.3 L 17.4 40.5 L 27.9 32.6 L 30.0 30.0 L 31.6 26.8 L 33.2 21.1 L 33.2 12.6 L 31.6 11.6 L 26.3 12.1 L 23.2 11.1 L 18.4 8.4 L 15.3 5.3 Z"}, {"figure_id": "hr_36187d530146_011", "variant_name": "Property 1=hr_36187d530146_011_anthropomorph_SE_Lilla_Arendal_Tanum_Tanum_449_1", "description": "Lilla Arendal Tanum / Tanum 449:1 (SE) | anthropomorph | Nordic Bronze Age (Montelius Per. I-VI) \u2014 Bohusl\u00e4n/Tanum Shoreline | shfa:shfa_130233 | 58.7455,11.2717 | CC BY 4.0", "d": "M 40.7 0.7 L 38.0 0.0 L 33.4 0.7 L 30.2 2.0 L 27.5 4.6 L 23.6 5.9 L 9.8 18.4 L 8.5 21.6 L 6.6 23.0 L 5.9 25.6 L 4.6 26.9 L 3.9 30.8 L 2.0 34.8 L 2.0 41.3 L 0.7 43.9 L 0.0 51.1 L 1.3 56.4 L 1.3 61.6 L 2.0 64.3 L 3.3 64.9 L 3.3 72.1 L 5.2 72.8 L 5.2 77.4 L 6.6 78.0 L 6.6 80.0 L 8.5 80.0 L 8.5 76.7 L 5.9 70.8 L 3.9 59.0 L 2.6 58.4 L 2.6 40.7 L 5.2 38.7 L 7.2 38.7 L 8.5 37.4 L 8.5 36.1 L 9.8 34.8 L 10.5 32.1 L 11.8 31.5 L 13.1 27.5 L 14.4 26.9 L 15.7 23.0 L 18.4 21.0 L 21.0 16.4 L 23.0 15.7 L 24.9 13.1 L 26.2 13.1 L 37.4 4.6 L 38.0 3.3 L 40.0 2.6 Z"}];

const page = await figma.getNodeByIdAsync("27:338");
if (!page || page.type !== "PAGE") throw new Error("Page 27:338 not found");
await figma.setCurrentPageAsync(page);

const [section, compSet] = await Promise.all([
  figma.getNodeByIdAsync(SECTION_ID),
  figma.getNodeByIdAsync(SET_ID)
]);
if (!section || section.type !== "SECTION") throw new Error("Section 42:17 not found");
if (!compSet || compSet.type !== "COMPONENT_SET" || compSet.parent.id !== section.id) throw new Error("Unexpected destination: " + SET_ID);
const inkStyles = (await figma.getLocalPaintStylesAsync()).filter(s => s.name === "Ink");
if (inkStyles.length !== 1) throw new Error("Expected one local Ink paint style; no components created");
const inkStyle = inkStyles[0];

// Detect existing count & deduplicate by variant name
const existingCount = compSet.children.length;
const existingNames = new Set(compSet.children.map(c => c.name));
const cols = 10;

const createdNodeIds = [];
const skippedNames = [];
let idx = existingCount;

for (const item of ITEMS) {
  if (existingNames.has(item.variant_name)) {
    skippedNames.push(item.variant_name);
    continue;
  }

  const vec = figma.createVector();
  vec.name = "path_" + item.figure_id;
  vec.vectorPaths = [{
    windingRule: "EVENODD",
    data: item.d
  }];
  await vec.setFillStyleIdAsync(inkStyle.id);
  vec.strokes = [];

  // Normalize to max 80px box preserving aspect ratio
  const maxDim = Math.max(vec.width, vec.height, 1);
  if (maxDim > 80.5 || maxDim < 79.5) {
    const sc = 80.0 / maxDim;
    vec.resize(Math.max(1, vec.width * sc), Math.max(1, vec.height * sc));
  }
  const vw = Math.max(1, Math.round(vec.width * 100) / 100);
  const vh = Math.max(1, Math.round(vec.height * 100) / 100);

  const comp = figma.createComponent();
  comp.name = item.variant_name;
  if (item.description) comp.description = item.description;
  comp.resize(vw, vh);
  comp.fills = [];
  comp.clipsContent = false;
  comp.appendChild(vec);
  vec.x = 0;
  vec.y = 0;

  const col = idx % cols;
  const row = Math.floor(idx / cols);
  compSet.appendChild(comp);
  comp.x = Math.round((20 + col * 118 + (80 - vw) / 2) * 100) / 100;
  comp.y = Math.round((20 + row * 134 + (80 - vh) / 2) * 100) / 100;

  existingNames.add(item.variant_name);
  createdNodeIds.push(comp.id);
  idx++;
}

// Resize COMPONENT_SET using exact verified grid formula
const totalChildren = compSet.children.length;
const rows = Math.max(1, Math.ceil(totalChildren / cols));
const setW = totalChildren < cols ? Math.max(compSet.width, 20 + Math.max(0, totalChildren - 1) * 118 + 80 + 20) : 1182;
const setH = 120 + Math.max(0, rows - 1) * 134;
compSet.resizeWithoutConstraints(setW, setH);

// Ensure 42:17 height accommodates expanded set without clipping
const neededSectionH = Math.ceil(compSet.y + compSet.height + 200);
if (neededSectionH > section.height || section.width < 7927) {
  section.resizeWithoutConstraints(Math.max(7927, section.width), Math.max(section.height, neededSectionH));
}

return {
  success: true,
  batch: "batch_062_human",
  category: "human",
  setId: compSet.id,
  addedCount: createdNodeIds.length,
  skippedCount: skippedNames.length,
  totalInSet: compSet.children.length,
  setBounds: { x: compSet.x, y: compSet.y, w: compSet.width, h: compSet.height },
  sectionBounds: { w: section.width, h: section.height },
  createdNodeIds
};
