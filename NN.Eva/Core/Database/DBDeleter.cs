using System;
using System.Collections.Generic;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Models.Database;

namespace NN.Eva.Core.Database
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class DBDeleter
    {
        /// <summary>
        /// Database configuarion
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBDeleter(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        /// <summary>
        /// Deleting the whole network (weights, neurons, layers and the network row) in one transaction.
        /// Layers and neurons are found in the database, so in-memory ids of the current network objects are not needed.
        /// </summary>
        /// <param name="networkId">Id of the network in table "networks"</param>
        /// <remarks>On error the transaction is rolled back when disposed and the exception is rethrown.</remarks>
        public void DeleteNetwork(Guid networkId)
        {
            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
            using (MySqlTransaction transaction = connection.BeginTransaction())
            {
                List<Guid> layerIds = DBSelector.SelectIDs(connection, transaction, DBSelector.LayersByNetworkQuery, networkId);

                foreach (Guid layerId in layerIds)
                {
                    List<Guid> neuronIds = DBSelector.SelectIDs(connection, transaction, DBSelector.NeuronsByLayerQuery, layerId);

                    foreach (Guid neuronId in neuronIds)
                    {
                        Delete(connection, transaction, DBSchema.Weights, DBSchema.NeuronIdColumn, neuronId);
                    }

                    Delete(connection, transaction, DBSchema.Neurons, DBSchema.LayerIdColumn, layerId);
                }

                Delete(connection, transaction, DBSchema.Layers, DBSchema.NetworkIdColumn, networkId);
                Delete(connection, transaction, DBSchema.Networks, DBSchema.IdColumn, networkId);

                transaction.Commit();
            }
        }

        public void DeleteFromTableNetworks(Guid id)
        {
            DeleteFromTable(id, DBSchema.Networks, DBSchema.IdColumn);
        }

        public void DeleteFromTableLayers(Guid networkId)
        {
            DeleteFromTable(networkId, DBSchema.Layers, DBSchema.NetworkIdColumn);
        }

        public void DeleteFromTableNeurons(Guid layerId)
        {
            DeleteFromTable(layerId, DBSchema.Neurons, DBSchema.LayerIdColumn);
        }

        public void DeleteFromTableWeights(Guid neuronId)
        {
            DeleteFromTable(neuronId, DBSchema.Weights, DBSchema.NeuronIdColumn);
        }

        private void DeleteFromTable(Guid id, DBTable table, string rowIdName)
        {
            try
            {
                using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
                {
                    Delete(connection, null, table, rowIdName, id);
                }
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBDeleteError, "Delete-error in table \"" + table.Name + "\"!\nID: " + id + "\n" + ex);
                throw;
            }
        }

        private static void Delete(MySqlConnection connection, MySqlTransaction transaction, DBTable table, string rowIdName, Guid id)
        {
            // The table and rowIdName are constants of DBSchema, never user input;
            // the id value is passed as a parameter:
            string query = DBSchema.DeleteQuery(table, rowIdName);

            using (var command = new MySqlCommand(query, connection, transaction))
            {
                command.Parameters.AddWithValue("@id", id.ToString());
                command.ExecuteNonQuery();
            }
        }
    }
}
