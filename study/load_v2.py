import os
import sys
import pinocchio as pin

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    mesh_dir = "/home/shw/pinocchio"

    if not os.path.exists(urdf_path):
        print(f"URDF path does not exist: {urdf_path}")
        sys.exit(1)

    print(f"Loading URDF from: {urdf_path}")
    print(f"Mesh directory: {mesh_dir}")

    # Load model
    try:
        model = pin.buildModelFromUrdf(urdf_path)
        print("Successfully loaded model!")
        print(f"Number of joints: {model.njoints}")
        print(f"Joint names: {list(model.names)}")
        print(f"nq: {model.nq}")
        print(f"nv: {model.nv}")
        
        # Try loading collision model
        try:
            collision_model = pin.buildGeomFromUrdf(model, urdf_path, pin.GeometryType.COLLISION, mesh_dir)
            print("Successfully loaded collision model!")
        except Exception as e:
            print(f"Failed to load collision model: {e}")

        # Try loading visual model
        try:
            visual_model = pin.buildGeomFromUrdf(model, urdf_path, pin.GeometryType.VISUAL, mesh_dir)
            print("Successfully loaded visual model!")
        except Exception as e:
            print(f"Failed to load visual model: {e}")

    except Exception as e:
        print(f"Failed to load model: {e}")

if __name__ == "__main__":
    main()
