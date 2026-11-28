using System;
using System.Collections.Generic;
using UnityEngine;

public class SceneGenerator : MonoBehaviour
{
    [SerializeField]
    private TextAsset SceneData;

    [Serializable]
    struct Model
    {
        public GameObject obj;
        public Vector3 size;
    }

    [SerializeField]
    private Dictionary<string, Model> objectTable;
    
    void Start()
    {
        foreach (KeyValuePair<string, Model> pair in objectTable)
        {
            if (pair.Value.size == Vector3.zero)
            {
                GameObject obj = objectTable[pair.Key].obj;
                objectTable[pair.Key] = new Model(){obj=obj, size=obj.GetComponent<Mesh>()};
            }
        }
    }
}
