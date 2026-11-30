#Use a checkerboard pattern with the following properties

#Property	                Value
#Inner corners	            10 × 7
#Number of squares	        11 × 8
#Individual square size	    25 mm
#Board dimensions	        275 × 200 mm
#Required images	        20–30 minimum

#Use a tool to create the checkerboard and print it on an A4 paper: ex https://markhedleyjones.com/projects/calibration-checkerboard-collection


import cv2
import numpy as np
import time
import os

from djitellopy import Tello


# ==========================================
# CONFIGURATION
# ==========================================

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Number of INNER checkerboard corners
CHECKERBOARD = (10, 7)

# Physical square size in meters
SQUARE_SIZE = 0.025

MINIMUM_IMAGES = 25

OUTPUT_FILE = "tello_calibration.npz"

SAVE_IMAGES = True
IMAGE_FOLDER = "calibration_images"


# ==========================================
# INITIALIZATION
# ==========================================

def main():

    print("\n================================")
    print("DJI TELLO CAMERA CALIBRATION")
    print("================================\n")

    os.makedirs(IMAGE_FOLDER, exist_ok=True)

    # Prepare checkerboard object points
    objp = np.zeros(
        (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
        np.float32
    )

    objp[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE

    object_points = []
    image_points = []

    image_size = None

    # Subpixel refinement criteria
    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    # ======================================
    # CONNECT TO TELLO
    # ======================================

    tello = Tello()

    try:

        print("Connecting to Tello...")

        tello.connect()

        print("Battery:", tello.get_battery(), "%")

        tello.streamon()

        frame_reader = tello.get_frame_read()

        print("\nCamera stream started.")

        print("\nControls:")
        print("C = Capture calibration image")
        print("Q = Calculate calibration")
        print("ESC = Exit")

        print("\nMove the checkerboard around.")
        print("Use different angles and distances.\n")

        last_capture = 0

        # ==================================
        # CALIBRATION IMAGE COLLECTION
        # ==================================

        while True:

            frame = frame_reader.frame

            if frame is None:
                time.sleep(0.01)
                continue

            # Work with the actual camera resolution
            height, width = frame.shape[:2]

            if image_size is None:
                image_size = (width, height)

                print(
                    f"Actual camera resolution: "
                    f"{width} x {height}"
                )

                if image_size != (
                    FRAME_WIDTH,
                    FRAME_HEIGHT
                ):
                    print(
                        "\nWARNING: Stream resolution differs "
                        "from configured resolution."
                    )

                    print(
                        "Calibration will use the actual "
                        "resolution of the received frames."
                    )

            display = frame.copy()

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            found, corners = cv2.findChessboardCornersSB(
                gray,
                CHECKERBOARD,
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )

            if found:

                cv2.drawChessboardCorners(
                    display,
                    CHECKERBOARD,
                    corners,
                    found
                )

                cv2.putText(
                    display,
                    "CHECKERBOARD DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    "Press C to capture",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    display,
                    "Searching for checkerboard...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                display,
                f"Images: {len(object_points)}",
                (20, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "Tello Camera Calibration",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # Capture calibration image
            if key == ord('c'):

                if not found:

                    print("Checkerboard not detected.")
                    continue

                if time.monotonic() - last_capture < 0.5:
                    continue

                # Refine detected corners
                refined_corners = cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    criteria
                )

                object_points.append(
                    objp.copy()
                )

                image_points.append(
                    refined_corners.copy()
                )

                last_capture = time.monotonic()

                image_number = len(object_points)

                print(
                    f"Captured image "
                    f"{image_number}"
                )

                if SAVE_IMAGES:

                    filename = os.path.join(
                        IMAGE_FOLDER,
                        f"calibration_{image_number:02d}.jpg"
                    )

                    cv2.imwrite(
                        filename,
                        frame
                    )

            # Finish calibration
            elif key == ord('q'):

                if len(object_points) < MINIMUM_IMAGES:

                    print(
                        f"\nNeed at least "
                        f"{MINIMUM_IMAGES} images."
                    )

                    print(
                        f"Currently have "
                        f"{len(object_points)}."
                    )

                    continue

                break

            elif key == 27:
                print("Calibration cancelled.")
                return

        cv2.destroyAllWindows()

        # ==================================
        # CALCULATE CAMERA CALIBRATION
        # ==================================

        print("\nCalculating camera calibration...")

        rms, camera_matrix, dist_coeffs, rvecs, tvecs = (
            cv2.calibrateCamera(
                object_points,
                image_points,
                image_size,
                None,
                None
            )
        )

        # ==================================
        # REPROJECTION ERROR
        # ==================================

        total_error = 0

        for i in range(len(object_points)):

            projected_points, _ = cv2.projectPoints(
                object_points[i],
                rvecs[i],
                tvecs[i],
                camera_matrix,
                dist_coeffs
            )

            error = cv2.norm(
                image_points[i],
                projected_points,
                cv2.NORM_L2
            ) / len(projected_points)

            total_error += error

        mean_error = total_error / len(object_points)

        # ==================================
        # DISPLAY RESULTS
        # ==================================

        print("\n================================")
        print("CALIBRATION RESULTS")
        print("================================")

        print("\nCamera matrix:")
        print(camera_matrix)

        print("\nDistortion coefficients:")
        print(dist_coeffs)

        print(f"\nRMS error: {rms:.5f}")
        print(f"Mean reprojection error: {mean_error:.5f}")

        # ==================================
        # SAVE CALIBRATION
        # ==================================

        np.savez(
            OUTPUT_FILE,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            image_width=image_size[0],
            image_height=image_size[1],
            rms=rms,
            mean_error=mean_error
        )

        print("\nCalibration saved successfully!")

        print("File:", OUTPUT_FILE)

        print("\n================================")

    except Exception as error:

        print("Calibration error:", error)

    finally:

        cv2.destroyAllWindows()

        try:
            tello.streamoff()
        except Exception:
            pass

        try:
            tello.end()
        except Exception:
            pass

        print("\nTello connection closed.")


if __name__ == "__main__":
    main()
