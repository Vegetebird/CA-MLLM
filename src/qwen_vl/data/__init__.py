import re

LLAVA_HOUND = {
    "annotation_path": "./data/train/llava_hound_255k.json",
    "data_path": "data/media/",
    "tag": "2d"
}

SPAR_7M_SCANNET = {
    "annotation_path": "./data/train/scannet_7799k_with3Dinfo.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SPAR_7M_SCANNETPP = {
    "annotation_path": "./data/train/scannetpp_5941k_with3Dinfo.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SPAR_7M_STRUCTURED3D = {
    "annotation_path": "./data/train/structured3d_2523k_with3Dinfo.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SPAR_7M_RXR = {
    "annotation_path": "./data/train/rxr_11k_with3Dinfo.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SCAN2CAP = {
    "annotation_path": "./data/train/scan2cap_train_32frames_with_intrinsics.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SCANREFER = {
    "annotation_path": "./data/train/scanrefer_train_32frames.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V2_SCANNET_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_scannet_1frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V2_3RSCAN_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_3rscan_rot90_1frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V2_MATTERPORT3D_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_matterport3d_1frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V2_ARKITSCENES_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_arkitscenes_1frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

OBJECTRON = {
    "annotation_path": "./data/train/Objectron_train_qa.json",
    "data_path": "data/media/",
    "tag": "3d"
}

SUNRGBD = {
    "annotation_path": "./data/train/SUNRGBD_train_qa.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V3_VIDEO_3RSCAN_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_3rscan_rot90_4frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V3_VIDEO_SCANNET_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_scannet_4frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V3_VIDEO_MATTERPORT3D_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_matterport3d_4frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

V3_VIDEO_ARKITSCENES_3DOD = {
    "annotation_path": "./data/train/embodiedscan_video3dod_bycategory_arkitscenes_4frames_100videosperscene_0interval.json",
    "data_path": "data/media/",
    "tag": "3d"
}

data_dict = {
    "llava_hound": LLAVA_HOUND,

    "spar_scannet": SPAR_7M_SCANNET,
    "spar_scannetpp": SPAR_7M_SCANNETPP,
    "spar_structured3d": SPAR_7M_STRUCTURED3D,
    "spar_rxr": SPAR_7M_RXR,

    "scan2cap": SCAN2CAP,
    "scanrefer": SCANREFER,

    "scannet_3dod": V2_SCANNET_3DOD,
    "3rscan_3dod": V2_3RSCAN_3DOD,
    "matterport3d_3dod": V2_MATTERPORT3D_3DOD,
    "arkitscenes_3dod": V2_ARKITSCENES_3DOD,

    "objectron": OBJECTRON,
    "sunrgbd": SUNRGBD,

    "3rscan_video3dod": V3_VIDEO_3RSCAN_3DOD,
    "scannet_video3dod": V3_VIDEO_SCANNET_3DOD,
    "matterport3d_video3dod": V3_VIDEO_MATTERPORT3D_3DOD,
    "arkitscenes_video3dod": V3_VIDEO_ARKITSCENES_3DOD,
}

_RATE_OK = re.compile(r'%(?P<rate>\d+(?:\.\d{1,2})?)$')
_RATE_TOO_PRECISE = re.compile(r'%\d+\.\d{3,}$')


def parse_sampling_rate(dataset_name: str) -> float:
    m = _RATE_OK.search(dataset_name)
    if m:
        return float(m.group('rate')) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for ds in dataset_names:
        sampling_rate = parse_sampling_rate(ds)

        dataset_name = _RATE_OK.sub('', ds)
        if dataset_name in data_dict:
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config["dataset_name"] = dataset_name
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list