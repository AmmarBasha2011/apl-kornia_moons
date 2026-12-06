"""مولّد تلقائياً — مكتبة kornia_moons لـ APL.

مكتبة kornia_moons للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية kornia_moons، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

KORNIA_MOONS_FUNCS = {
    "كورنيا_مونس_فيتور_إلى_تورتش": "kornia_moons.feature.to_torch",
    "كورنيا_مونس_فيتور_إلى_نب": "kornia_moons.feature.to_np",
    "كورنيا_مونس_فيتور_إلى_نومبي_يماج": "kornia_moons.feature.to_numpy_image",
    "كورنيا_مونس_فيتور_افتح_CV_ديتيكتور_كورنيا": "kornia_moons.feature.OpenCVDetectorKornia",
    "كورنيا_مونس_فيتور_افتح_CV_ديتيكتور_كورنيا_فوروارد": "kornia_moons.feature.OpenCVDetectorKornia.forward",
    "كورنيا_مونس_فيتور_افتح_CV_ديتيكتور_ويث_اف_نيت_كورنيا": "kornia_moons.feature.OpenCVDetectorWithAffNetKornia",
    "كورنيا_مونس_فيتور_افتح_CV_ديتيكتور_ويث_اف_نيت_كورنيا_فوروارد": "kornia_moons.feature.OpenCVDetectorWithAffNetKornia.forward",
    "كورنيا_مونس_فيتور_افتح_CV_فيتور_كورنيا": "kornia_moons.feature.OpenCVFeatureKornia",
    "كورنيا_مونس_فيتور_افتح_CV_فيتور_كورنيا_فوروارد": "kornia_moons.feature.OpenCVFeatureKornia.forward",
    "كورنيا_مونس_فيتور_كف_2_مطابقات_فروم_كورنيا": "kornia_moons.feature.cv2_matches_from_kornia",
    "كورنيا_مونس_فيتور_كورنيا_مطابقات_فروم_كف_2": "kornia_moons.feature.kornia_matches_from_cv2",
    "كورنيا_مونس_فيتور_لاف_فروم_وبينكف_ORB_كبتس": "kornia_moons.feature.laf_from_opencv_ORB_kpts",
    "كورنيا_مونس_فيتور_لاف_فروم_وبينكف_SIFT_كبتس": "kornia_moons.feature.laf_from_opencv_SIFT_kpts",
    "كورنيا_مونس_فيتور_لاف_فروم_وبينكف_كبتس": "kornia_moons.feature.laf_from_opencv_kpts",
    "كورنيا_مونس_فيتور_ماك_كيبوينتس_وبريغت": "kornia_moons.feature.make_keypoints_upright",
    "كورنيا_مونس_فيتور_وبينكف_ORB_كبتس_فروم_لاف": "kornia_moons.feature.opencv_ORB_kpts_from_laf",
    "كورنيا_مونس_فيتور_وبينكف_SIFT_كبتس_فروم_لاف": "kornia_moons.feature.opencv_SIFT_kpts_from_laf",
    "كورنيا_مونس_فيتور_وبينكف_كبتس_فروم_لاف": "kornia_moons.feature.opencv_kpts_from_laf",
    "كورنيا_مونس_فيز_بلوت_أسطر": "kornia_moons.viz.plot_lines",
    "كورنيا_مونس_فيز_بلوت_كولور_سطر_مطابقات": "kornia_moons.viz.plot_color_line_matches",
    "كورنيا_مونس_فيز_بلوت_يماجيس": "kornia_moons.viz.plot_images",
    "كورنيا_مونس_فيز_دراو_LAF_مطابقات": "kornia_moons.viz.draw_LAF_matches",
    "كورنيا_مونس_فيز_دراو_LAF_مطابقات_فروم_نتيجة_قاموس": "kornia_moons.viz.draw_LAF_matches_from_result_dict",
    "كورنيا_مونس_فيز_دراو_LAF_ينليرس_بيرسبيكتيف_ريبجوجيكتيد": "kornia_moons.viz.draw_LAF_inliers_perspective_repjojected",
    "كورنيا_مونس_فيز_دراو_بوينت_مطابقات": "kornia_moons.viz.draw_point_matches",
    "كورنيا_مونس_فيز_دراو_يبيبولار_يرورس_ين_سينجل_يماج": "kornia_moons.viz.draw_epipolar_errors_in_single_image",
    "كورنيا_مونس_فيز_فيسواليز_LAF": "kornia_moons.viz.visualize_LAF",
    "كورنيا_مونس_فيز_يبيلينيس_إلى_بدء_نهاية_بوينتس": "kornia_moons.viz.epilines_to_start_end_points",
}

KORNIA_MOONS_CONSTS = {
}

IMPORT_MODULES = ['kornia_moons', 'kornia_moons.feature', 'kornia_moons.viz']
IMPORT_CHECK = r"(?<![\w.])(?:kornia_moons)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

KORNIA_MOONS_HELP = [
    "# kornia_moons - مكتبة kornia_moons للغة APL",
]

_KORNIA_MOONS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _kornia_moons_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in KORNIA_MOONS_CONSTS:
        return KORNIA_MOONS_CONSTS[word]
    if word in KORNIA_MOONS_FUNCS:
        return KORNIA_MOONS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def KORNIA_MOONS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _KORNIA_MOONS_TOKEN.sub(_kornia_moons_replace, text)
