using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

public class SceneGenerator : MonoBehaviour
{
    [SerializeField]
    private TextAsset sceneData;

    [Serializable]
    public struct ModelEntry
    {
        public string objectClass;
        public Model model;
    }

    [Serializable]
    public struct Model
    {
        public GameObject prefab;
        public Vector3 size;
        public Vector3 offset;
    }

    [Serializable]
    struct BoundingData
    {
        public string object_class;
        public float pos_x;
        public float pos_y;
        public float pos_z;
        public float theta;
        public float bounding_x;
        public float bounding_y;
        public float bounding_z;
    }

    [Serializable]
    struct Data
    {
        public BoundingData[] objects;
    }

    [SerializeField]
    private List<ModelEntry> modelEntries = new();

    private Dictionary<string, Model> modelTable = new();
    private Dictionary<string, Model> processedModelTable;

    [Header("Debug")]
    private Mesh boxmesh;
    private Material boxMaterial;

    private enum DebugMode
    {
        Off,
        On,
        Mixed
    }

    [SerializeField]
    private DebugMode debugMode = DebugMode.Off;

    public string ActiveImagePath { get; private set; }

    void ProcessModelTable()
    {
        modelTable = new Dictionary<string, Model>(StringComparer.OrdinalIgnoreCase);
        foreach (ModelEntry entry in modelEntries)
        {
            if (!string.IsNullOrWhiteSpace(entry.objectClass) && entry.model.prefab != null)
            {
                modelTable[entry.objectClass.Trim()] = entry.model;
            }
        }

        processedModelTable = new Dictionary<string, Model>(StringComparer.OrdinalIgnoreCase);
        foreach (KeyValuePair<string, Model> pair in modelTable)
        {
            Model model = pair.Value;
            if (pair.Value.size.x <= 0 || pair.Value.size.y <= 0 || pair.Value.size.z <= 0)
            {
                print("Model " + pair.Key + " does not contain a size, generating default from mesh data");
                MeshFilter mf = model.prefab.GetComponentInChildren<MeshFilter>();
                if (mf != null && mf.sharedMesh != null)
                {
                    Mesh mesh = mf.sharedMesh;
                    model.size = mesh.bounds.size;
                    model.offset = (mesh.bounds.extents.y - mesh.bounds.center.y) * Vector3.up;
                }
                else
                {
                    model.size = Vector3.one;
                    model.offset = Vector3.zero;
                }
            }
            processedModelTable.Add(pair.Key, model);
        }
    }

    void InstantiateDebugModel(BoundingData bound)
    {
        GameObject obj = new("Debug " + bound.object_class, new Type[] { typeof(MeshFilter), typeof(MeshRenderer) });
        obj.transform.Translate(bound.pos_x, bound.pos_y + bound.bounding_y / 2, bound.pos_z, Space.World);
        obj.transform.Rotate(Vector3.up, bound.theta, Space.World);
        obj.transform.localScale = new Vector3(bound.bounding_x, bound.bounding_y, bound.bounding_z);
        obj.GetComponent<MeshFilter>().mesh = boxmesh;
        obj.GetComponent<MeshRenderer>().material = boxMaterial;
    }

    void InstantiateModel(BoundingData bound, IReadOnlyDictionary<string, Model> models)
    {
        if (!models.TryGetValue(bound.object_class, out Model model))
        {
            Debug.LogWarning($"[SceneGenerator] No prefab registered for '{bound.object_class}', rendering debug box instead.");
            InstantiateDebugModel(bound);
            return;
        }

        Vector3 position = new Vector3(bound.pos_x, bound.pos_y, bound.pos_z) + model.offset * bound.bounding_y / model.size.y;
        GameObject wrapper = new("Instantiated " + bound.object_class);
        GameObject obj = Instantiate(model.prefab);
        obj.transform.localScale = Vector3.one;
        obj.transform.SetParent(wrapper.transform);
        obj.transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
        wrapper.transform.Translate(position, Space.World);
        wrapper.transform.Rotate(Vector3.up, bound.theta, Space.World);
        wrapper.transform.localScale = new Vector3(bound.bounding_x / model.size.x, bound.bounding_y / model.size.y, bound.bounding_z / model.size.z);
        print(bound.object_class + new Vector3(bound.bounding_x, bound.bounding_y, bound.bounding_z).ToString() + model.size.ToString());
    }

    private string ResolveSceneJson()
    {
#if UNITY_EDITOR
        bool launchedFromDropBox = EditorPrefs.GetBool("Scene3_DropBox_Launched", false);
        string droppedPath = EditorPrefs.GetString("Scene3_DropBox_ImagePath", string.Empty);
        EditorPrefs.SetBool("Scene3_DropBox_Launched", false);

        if (launchedFromDropBox && !string.IsNullOrEmpty(droppedPath))
        {
            ActiveImagePath = droppedPath;
            Debug.Log($"[SceneGenerator] Received DropBox image: {ActiveImagePath}");

            // Look for a matching sidecar JSON generated by Stage 2 (e.g., room.png -> room.json)
            string sidecarJsonPath = Path.ChangeExtension(droppedPath, ".json");
            if (File.Exists(sidecarJsonPath))
            {
                Debug.Log($"[SceneGenerator] Loading Stage 2 JSON from: {sidecarJsonPath}");
                return File.ReadAllText(sidecarJsonPath);
            }

            Debug.Log("[SceneGenerator] No sidecar .json found next to image yet; falling back to assigned sceneData.");
        }
#endif
        return sceneData != null ? sceneData.text : string.Empty;
    }

    void Start()
    {
        boxmesh = Resources.GetBuiltinResource<Mesh>("Cube.fbx");
        boxMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard"));
        ProcessModelTable();

        string jsonText = ResolveSceneJson();
        if (string.IsNullOrWhiteSpace(jsonText))
        {
            Debug.LogWarning("[SceneGenerator] No JSON scene data available to generate.");
            return;
        }

        Data data = JsonUtility.FromJson<Data>(jsonText);
        if (data.objects == null)
        {
            return;
        }

        foreach (BoundingData bound in data.objects)
        {
            if (debugMode == DebugMode.On || debugMode == DebugMode.Mixed)
            {
                InstantiateDebugModel(bound);
            }
            if (debugMode == DebugMode.Mixed || debugMode == DebugMode.Off)
            {
                InstantiateModel(bound, processedModelTable);
            }
        }
    }
}