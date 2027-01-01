from chris.helper import load_meta

frames = load_meta()
print("Number of frames:", len(frames))
print("Fields in each frame:", frames[0]._fieldnames)
print("First frame name:", frames[0].sequenceName)