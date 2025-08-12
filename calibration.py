import numpy as np
import matplotlib.pyplot as plt
from aniposelib.boards import CharucoBoard, Checkerboard
from aniposelib.cameras import CameraGroup
import h5py
import imageio
from pathlib import Path
from typing import Tuple, List, Dict, Union, Optional
from random import sample
import toml
import cv2
from cv2 import aruco

# ARUCO 마커 딕셔너리 정의
ARUCO_DICTS = {
    (4, 50): aruco.DICT_4X4_50,
    (5, 50): aruco.DICT_5X5_50,
    (6, 50): aruco.DICT_6X6_50,
    (7, 50): aruco.DICT_7X7_50,
    (4, 100): aruco.DICT_4X4_100,
    (5, 100): aruco.DICT_5X5_100,
    (6, 100): aruco.DICT_6X6_100,
    (7, 100): aruco.DICT_7X7_100,
    (4, 250): aruco.DICT_4X4_250,
    (5, 250): aruco.DICT_5X5_250,
    (6, 250): aruco.DICT_6X6_250,
    (7, 250): aruco.DICT_7X7_250,
    (4, 1000): aruco.DICT_4X4_1000,
    (5, 1000): aruco.DICT_5X5_1000,
    (6, 1000): aruco.DICT_6X6_1000,
    (7, 1000): aruco.DICT_7X7_1000,
}


def make_histogram(
    detections: np.ndarray,
    reprojections: np.ndarray,
    save_path: str = "histogram.png",
):
    """
    재투영 오차의 히스토그램을 시각화합니다.

    인자:
        detections: (n_cams, n_frames, n_corners, 2) 형태의 검출된 코너 위치 배열
        reprojections: (n_cams, n_frames, n_corners, 2) 형태의 재투영된 코너 위치 배열
        save_path: 그림을 저장할 경로. 빈 문자열이면 저장하지 않음
    """
    reprojection_error = np.linalg.norm((detections - reprojections), axis=-1)
    fig = plt.figure(figsize=(8, 6), facecolor="w", dpi=120)

    plt.hist(reprojection_error.ravel(), bins=np.linspace(0, 25, 50), density=True)
    plt.title("Reprojection Error Distribution (All Views)")  # 영어로 변경
    plt.xlabel("Error (px)")  # 영어로 변경
    plt.ylabel("Probability Density Function (PDF)")  # 영어로 변경

    save = len(save_path) > 0

    if save:
        plt.savefig(save_path, format="png", dpi="figure")


def make_reproj_imgs(
    detections: np.ndarray,
    reprojections: np.ndarray,
    frames: List[int],
    session: str,
    excluded_views: Tuple[str] = (),
    n_samples=4,
    save_path: str = "reproj_imgs",
):
    """
    캘리브레이션 보드 코너의 시각화 이미지를 생성합니다.

    인자:
        detections: (n_cams, n_frames, n_corners, 2) 형태의 검출된 코너 배열
        reprojections: (n_cams, n_frames, n_corners, 2) 형태의 재투영된 코너 배열
        frames: 각 뷰에서 사용된 프레임 번호 리스트
        session: 캘리브레이션 보드 이미지가 저장된 세션 폴더 경로
        excluded_views: 제외할 카메라 뷰 이름 튜플
        n_samples: 각 뷰별로 생성할 이미지 개수
        save_path: 이미지를 저장할 폴더 경로. 빈 문자열이면 저장하지 않음
    """
    view_folders = sorted(
        [
            x
            for x in Path(session).iterdir()
            if x.is_dir() and x.name not in excluded_views
        ]
    )
    sampled_frames = sample(frames, n_samples)

    for i, view in enumerate(view_folders):
        # 캘리브레이션에 사용된 동영상 파일과 동일한 패턴으로 파일을 찾도록 수정
        video_pattern = f"*-{view.name}-calibration.mp4"
        image_path = list(view.glob(video_pattern))

        if not image_path:
            print(f"경고: '{view.name}' 뷰의 재투영 시각화 파일을 생성할 수 없습니다. 캘리브레이션 동영상을 찾지 못했습니다.")
            continue  # 동영상을 찾지 못하면 해당 뷰는 건너뛰기
            
        vid = imageio.get_reader(image_path[0], "ffmpeg")

        for frame in sampled_frames:
            img = vid.get_data(frame)

            fig = plt.figure(figsize=(14, 12), dpi=120, facecolor="w")
            plt.scatter(
                detections[i, frames.index(frame), :, 0],
                detections[i, frames.index(frame), :, 1],
                s=300,
                color="r",
                marker="+",
                label="Detection",
                lw=2.5,
            )  # 영어로 변경
            plt.scatter(
                reprojections[i, frames.index(frame), :, 0],
                reprojections[i, frames.index(frame), :, 1],
                s=300,
                color="g",
                marker="x",
                label="Reprojection",
                lw=2.5,
            )  # 영어로 변경
            plt.imshow(img, cmap="gray")
            plt.xticks([])
            plt.yticks([])
            plt.legend()

            if len(str(save_path)) > 0:
                output_dir = Path(save_path) / view.name
                output_dir.mkdir(parents=True, exist_ok=True)
                output_file = output_dir / f"reprojection-{frame}.png"
                fig.savefig(output_file.as_posix(), bbox_inches="tight")
                plt.close(fig)


def get_metadata(
    corner_data: List[List[Dict]], cgroup: CameraGroup, save_path: str = "metadata.h5"
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    캘리브레이션을 위한 메타데이터를 생성합니다.

    인자:
        corner_data: 각 카메라별 프레임별 코너 정보가 담긴 리스트
        cgroup: 카메라 파라미터가 담긴 CameraGroup 객체
        save_path: 메타데이터를 저장할 파일 경로. 빈 문자열이면 저장하지 않음

    반환:
        common_frames: 모든 뷰에서 충분히 검출된 캘리브레이션 보드 이미지의 프레임 인덱스 리스트
        common_corners: 모든 뷰에서 공통으로 검출된 코너 위치 배열
        corner_3d: 삼각측량된 코너의 3D 좌표 배열
        corners_reproj: 각 뷰로 재투영된 코너 위치 배열
    """
    frames_per_view = [
        [x[i]["framenum"][1] for i in range(len(x))] for x in corner_data
    ]

    common_frames = list(set.intersection(*[set(x) for x in frames_per_view]))

    idxs_per_view = [
        [x.index(frame) for frame in common_frames] for x in frames_per_view
    ]

    raw_detections = [
        np.stack([x[i]["filled"].squeeze() for i in range(len(x))], axis=0)
        for x in corner_data
    ]

    common_corners = np.stack(
        [
            view_corners[view_idxs]
            for view_corners, view_idxs in zip(raw_detections, idxs_per_view)
        ],
        axis=0,
    )

    corners_3d = cgroup.triangulate_optim(common_corners)
    corners_reproj = cgroup.project(corners_3d).reshape(
        (len(raw_detections), len(common_frames), -1, 2)
    )

    if len(save_path) > 0:
        cam_names = cgroup.get_names()
        with h5py.File(save_path, "w") as f:
            f.create_dataset(
                "frames",
                data=common_frames,
                chunks=True,
                compression="gzip",
                compression_opts=1,
            )

            f.create_dataset(
                "detected_corners",
                data=common_corners,
                chunks=True,
                compression="gzip",
                compression_opts=1,
            )

            f.create_dataset(
                "triangulated_corners",
                data=corners_3d,
                chunks=True,
                compression="gzip",
                compression_opts=1,
            )

            f.create_dataset(
                "reprojected_corners",
                data=corners_reproj,
                chunks=True,
                compression="gzip",
                compression_opts=1,
            )

            f["frames"].attrs[
                "Description"
            ] = "The frames that were detected across all views."

            f["detected_corners"].attrs["Description"] = (
                "Shape: (n_cams, n_frames, n_corners, 2). " f"View order: {cam_names}."
            )

            f["triangulated_corners"].attrs[
                "Description"
            ] = "Shape: (n_frames, n_corners, 3)."

            f["reprojected_corners"].attrs["Description"] = (
                "Shape: (n_cams, n_corners, n_nodes, 2). " f"View order: {cam_names}."
            )

    metadata = (common_frames, common_corners, corners_3d, corners_reproj)
    return metadata


def make_calibration_videos(view: str) -> str:
    """
    캘리브레이션 보드 이미지로부터 비디오를 생성합니다.
    (새로운 비디오 파일을 생성하는 로직)

    인자:
        view: 캘리브레이션 보드 이미지가 저장된 뷰 폴더 경로

    반환:
        fname: 생성된 비디오 파일 경로
    """
    # 각 view 폴더 안에 calibration.mp4 파일 생성
    output_path = Path(view) / "calibration.mp4"
    calibration_imgs = sorted(list(Path(view).glob("*.jpg")))
    
    if not calibration_imgs:
        raise FileNotFoundError(f"'{view}' 폴더에 JPG 이미지 파일이 없습니다.")
    
    writer = imageio.get_writer(output_path.as_posix(), fps=30)
    for img in calibration_imgs:
        writer.append_data(imageio.imread(img))
    writer.close()

    return output_path.as_posix()


def read_board(board_file: str, toml_dir: str = "/home/yejin/nas01/yejin/SLEAP_Anipose/practice/toml_files") -> Union[CharucoBoard, Checkerboard]:
    """
    캘리브레이션 보드 정보를 담은 toml 파일을 읽어옵니다.

    인자:
        board_file: 캘리브레이션 보드 toml 파일 경로 또는 파일명
        toml_dir: board_file이 상대 경로일 경우 탐색할 디렉토리

    반환:
        CharucoBoard 또는 Checkerboard 객체
    """
    if not Path(board_file).is_absolute():
        board_path = Path(toml_dir) / board_file
    else:
        board_path = Path(board_file)

    if board_path.suffix != ".toml":
        board_path = board_path.with_suffix(".toml")

    if not board_path.exists():
        raise FileNotFoundError(f"캘리브레이션 보드 파일이 존재하지 않습니다: {board_path}")
    board_dict = toml.load(board_path.as_posix())

    if "marker_length" in board_dict:
        board = CharucoBoard(
            squaresX=board_dict["board_x"],
            squaresY=board_dict["board_y"],
            square_length=board_dict["square_length"],
            marker_length=board_dict["marker_length"],
            marker_bits=board_dict["marker_bits"],
            dict_size=board_dict["dict_size"],
        )
    else:
        board = Checkerboard(
            squaresX=board_dict["board_x"],
            squaresY=board_dict["board_y"],
            square_length=board_dict["square_length"],
        )
    return board


def write_board(
    board_name: str,
    board_x: int,
    board_y: int,
    square_length: float,
    marker_length: Optional[float] = None,
    marker_bits: Optional[int] = None,
    dict_size: Optional[int] = None,
):
    """
    캘리브레이션 보드 정보를 toml 파일로 저장합니다.

    인자:
        board_name: 저장할 파일 이름
        board_x: 보드의 가로 칸 개수
        board_y: 보드의 세로 칸 개수
        square_length: 한 칸의 길이
        marker_length: 마커의 길이 (Charuco 보드만 해당)
        marker_bits: 마커 이미지의 비트 수 (Charuco 보드만 해당)
        dict_size: 마커 인코딩에 사용되는 딕셔너리 크기 (Charuco 보드만 해당)
    """
    board_dict = {
        "board_x": board_x,
        "board_y": board_y,
        "square_length": square_length,
    }

    if marker_bits is not None:
        if (marker_bits, dict_size) not in ARUCO_DICTS.keys():
            raise Exception("Invalid marker bits or dictionary size.")

        charuco_specific_dict = {
            "marker_length": marker_length,
            "marker_bits": marker_bits,
            "dict_size": dict_size,
        }

        board_dict.update(charuco_specific_dict)

    with open(board_name, "w") as f:
        toml.dump(board_dict, f)


def draw_board(
    board_name: str,
    board_x: int,
    board_y: int,
    square_length: float,
    marker_length: float,
    marker_bits: int,
    dict_size: int,
    img_width: int,
    img_height: int,
    save: str = "",
):
    """
    Charuco 캘리브레이션 보드를 그려서 jpg 파일로 저장합니다.

    참고: CheckerBoard.draw는 아직 지원되지 않습니다.

    인자:
        board_name: 이미지를 저장할 경로(.jpg)
        board_x: 보드의 가로 칸 개수
        board_y: 보드의 세로 칸 개수
        square_length: 한 칸의 길이(미터)
        marker_length: 마커의 길이(미터)
        marker_bits: aruco 마커의 비트 수
        dict_size: aruco 마커 인코딩 딕셔너리 크기
        img_width: 이미지 가로 픽셀
        img_height: 이미지 세로 픽셀
        save: 보드 파라미터를 저장할 경로. 빈 문자열이면 저장하지 않음
    """
    if (marker_bits, dict_size) not in ARUCO_DICTS.keys():
        raise Exception("Invalid marker bits or dictionary size.")
    else:
        aruco_dict = aruco.getPredefinedDictionary(
            ARUCO_DICTS[(marker_bits, dict_size)]
        )

    charuco_board = aruco.CharucoBoard_create(
        board_x, board_y, square_length, marker_length, aruco_dict
    )

    imboard = charuco_board.draw((img_width, img_height))
    cv2.imwrite(board_name, imboard)

    if save:
        write_board(
            save,
            board_x,
            board_y,
            square_length,
            marker_length,
            marker_bits,
            dict_size,
        )


def determine_board_type(
    board: Union[str, CharucoBoard, Checkerboard, Dict], toml_dir: str = "/home/yejin/nas01/yejin/SLEAP_Anipose/practice/toml_files"
) -> Union[CharucoBoard, Checkerboard]:
    """
    입력값으로부터 캘리브레이션 보드 타입을 결정합니다.

    인자:
        board: board.toml 파일 경로, CharucoBoard 객체, Checkerboard 객체, 또는 보드 파라미터 딕셔너리
        toml_dir: board_file이 상대 경로일 경우 탐색할 디렉토리

    반환:
        CharucoBoard 또는 Checkerboard 객체

    예외:
        Exception: 입력값이 올바르지 않은 경우
    """
    if isinstance(board, str):
        calib_board = read_board(board, toml_dir=toml_dir)
    elif isinstance(board, CharucoBoard) or isinstance(board, Checkerboard):
        calib_board = board
    elif type(board) == dict:
        if "marker_length" in board:
            calib_board = CharucoBoard(
                squaresX=board["board_x"],
                squaresY=board["board_y"],
                square_length=board["square_length"],
                marker_length=board["marker_length"],
                marker_bits=board["marker_bits"],
                dict_size=board["dict_size"],
            )
        else:
            calib_board = Checkerboard(
                squaresX=board["board_x"],
                squaresY=board["board_y"],
                square_length=board["square_length"],
            )
    else:
        raise Exception("Invalid board input.")

    return calib_board


def calibrate(
    session: str,
    board: Union[str, CharucoBoard, Checkerboard, Dict],
    excluded_views: Tuple[str] = (),
    calib_fname: str = "calibration.toml",
    metadata_fname: str = "metadata.h5",
    histogram_path: str = "histogram.png",
    reproj_path: str = "reproj_imgs",
    toml_dir: str = "/home/yejin/nas01/yejin/SLEAP_Anipose/practice/toml_files",
) -> Tuple[CameraGroup, Optional[Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]]]:
    """
    주어진 세션에 대해 카메라를 캘리브레이션합니다.

    인자:
        session: 캘리브레이션할 세션 경로 (각 뷰 폴더에 캘리브레이션 보드 이미지 포함)
        board: board.toml 파일 경로, CharucoBoard 객체, Checkerboard 객체, 또는 보드 파라미터 딕셔너리
        excluded_views: 캘리브레이션에서 제외할 카메라 뷰 이름 튜플
        calib_fname: 캘리브레이션 결과를 저장할 파일 경로(.toml). 빈 문자열이면 저장하지 않음
        metadata_fname: 캘리브레이션 메타데이터를 저장할 파일 경로(.h5). 빈 문자열이면 저장하지 않음
        histogram_path: 재투영 오차 히스토그램을 저장할 경로. 빈 문자열이면 저장하지 않음
        reproj_path: 보드 재투영 이미지를 저장할 경로. 빈 문자열이면 저장하지 않음
        toml_dir: board_file이 상대 경로일 경우 탐색할 디렉토리

    반환:
        cgroup: 각 뷰의 카메라 파라미터가 담긴 CameraGroup 객체
        metadata: metadata_fname이 지정된 경우, (frames, detections, triangulations, reprojections) 튜플.
                  지정되지 않은 경우 None.
    """
    views = sorted(
        [
            x
            for x in Path(session).iterdir()
            if x.is_dir() and x.name not in excluded_views
        ]
    )
    cam_names = [x.name for x in views]
    cgroup = CameraGroup.from_names(cam_names)

    calib_videos = []
    for view in views:
        # 사용자 파일 이름 형식에 맞춰 동영상 파일 탐색 패턴 정의
        # 예: 'back' 뷰일 경우, "*-back-calibration.mp4" 패턴을 찾습니다.
        # 'calibraiton' 오타는 일단 'calibration'으로 가정했습니다.
        video_pattern = f"*-{view.name}-calibration.mp4"

        # 해당 패턴에 맞는 비디오 파일 목록을 가져옵니다.
        calib_video = list(view.glob(video_pattern))

        if not calib_video:
            # 동영상 파일이 없을 경우 (위 패턴과 이름이 다를 경우 포함)
            print(f"'{view}' 폴더에 '{video_pattern}' 패턴에 맞는 캘리브레이션 비디오가 없습니다.")
            print("캘리브레이션 비디오 생성 로직을 시도합니다...")
            
            # 이전에 비디오가 없으면 JPG 파일로 비디오를 만드는 로직
            # 하지만 현재는 비디오가 있다고 가정하고 파일 검색만 수정하므로,
            # 이 부분이 실행되면 JPG 파일이 없다는 오류가 다시 발생할 수 있습니다.
            # 이 오류가 발생하지 않도록, 비디오를 찾지 못하면 해당 뷰를 건너뛰도록 하는 것이 더 안전합니다.
            
            # 따라서 비디오를 찾지 못하면 해당 뷰는 무시하고 다음으로 넘어갑니다.
            print(f"오류: 비디오 파일이 없으므로 이 뷰('{view.name}')는 건너뜁니다.")
            continue

        calib_videos.append([calib_video[0].as_posix()])

    calib_board = determine_board_type(board=board, toml_dir=toml_dir)

    _, corners = cgroup.calibrate_videos(calib_videos, calib_board)

    if calib_fname:
        cgroup.dump(calib_fname)

    if metadata_fname:
        frames, detections, triangulations, reprojections = get_metadata(
            corners, cgroup, metadata_fname
        )

        if histogram_path:
            make_histogram(detections, reprojections, histogram_path)

        if reproj_path:
            make_reproj_imgs(
                detections,
                reprojections,
                frames,
                session,
                excluded_views,
                n_samples=4,
                save_path=reproj_path,
            )

        metadata = (frames, detections, triangulations, reprojections)
        return (cgroup, metadata)
    else:
        return (cgroup, None)

# 아래 코드는 테스트를 위한 부분입니다.
if __name__ == "__main__":
    # 이 부분은 'run_calibration.py' 파일에 넣어야 하는 코드 예시입니다.
    session_path = "/home/yejin/nas01/yejin/SLEAP_Anipose/practice/KAIST"
    board_file_path = "board.toml" # toml_files 폴더에 있으므로 파일 이름만 지정

    print("캘리브레이션을 시작합니다...")
    cgroup, metadata = calibrate(
        session=session_path,
        board=board_file_path,
        calib_fname="/home/yejin/nas01/yejin/SLEAP_Anipose/practice/calibration_result.toml",
        metadata_fname="/home/yejin/nas01/yejin/SLEAP_Anipose/practice/metadata.h5",
        histogram_path="/home/yejin/nas01/yejin/SLEAP_Anipose/practice/histogram.png",
        reproj_path="/home/yejin/nas01/yejin/SLEAP_Anipose/practice/reproj_imgs",
    )
    print("캘리브레이션이 성공적으로 완료되었습니다.")
    print("캘리브레이션 결과:", cgroup)
    if metadata:
        print("메타데이터(프레임 수):", len(metadata[0]))
