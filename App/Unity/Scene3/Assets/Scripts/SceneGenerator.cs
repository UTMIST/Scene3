using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UIElements;

public class SceneGenerator : MonoBehaviour
{
    [SerializeField]
    private TextAsset sceneData;

    [Serializable]
    struct Model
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

    // Struct which matches the json format
    struct Data
    {
        public BoundingData[] objects;
    }

    [SerializeField]
    private Dictionary<string, Model> modelTable;
    [SerializeField]
    private Dictionary<string, Model> processedModelTable;


    [Header("Debug")]
    // fallback used when object class isn't recognizec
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

    void ProcessModelTable()
    {
        processedModelTable = new();
        foreach (KeyValuePair<string, Model> pair in modelTable)
        {
            Model model = pair.Value;
            if (pair.Value.size.x <= 0 || pair.Value.size.y <= 0 || pair.Value.size.z <= 0)
            {
                print("Model " + pair.Key + " does not contain a size, generating default from mesh data");
                Mesh mesh = model.prefab.GetComponent<MeshFilter>().sharedMesh;
                model.size = mesh.bounds.size;
                model.offset = (mesh.bounds.extents.y - mesh.bounds.center.y) * Vector3.up;
            }
            processedModelTable.Add(pair.Key, model);
        }
    }

    void InstantiateDebugModel(BoundingData bound)
    {
        GameObject obj = new("Debug " + bound.object_class, new Type[]{typeof(MeshFilter), typeof(MeshRenderer)});
        obj.transform.Translate(bound.pos_x, bound.pos_y + bound.bounding_y / 2, bound.pos_z, Space.World);
        obj.transform.Rotate(Vector3.up, bound.theta, Space.World);
        obj.transform.localScale = new Vector3(bound.bounding_x, bound.bounding_y, bound.bounding_z);
        MeshFilter filter = obj.GetComponent<MeshFilter>();
        obj.GetComponent<MeshFilter>().mesh = boxmesh;
        obj.GetComponent<MeshRenderer>().material = boxMaterial;
    }

    void InstantiateModel(BoundingData bound, IReadOnlyDictionary<string, Model> models)
    {
        Model model = models[bound.object_class];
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
    
    void Start()
    {
        boxmesh = Resources.GetBuiltinResource<Mesh>("Cube.fbx");
        boxMaterial = new Material(Shader.Find("Standard"));
        ProcessModelTable();

        Data data = JsonUtility.FromJson<Data>(sceneData.ToString());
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
