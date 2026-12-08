-- Schema of the database NN.Eva saves networks to (MySQL 5.7+ / 8.x).
--
-- ServiceEvaNN.BackupMemory and ServiceEvaRL.BackupMemory with a DatabaseConfig save the network here,
-- DBMemoryLoad loads it, DBMemoryAbort deletes the last saved one.
-- The library names every column it writes and reads (see NN.Eva/Core/Database/DBSchema.cs),
-- so columns may be added to the tables and their order may differ.
--
-- Every GUID is stored as text "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx".
-- A network is saved in one transaction, so the tables must be transactional (InnoDB).
-- Child rows are deleted before their parents, so the foreign keys need no ON DELETE CASCADE.

CREATE TABLE IF NOT EXISTS `networks` (
    `id`               CHAR(36)     NOT NULL,
    `userId`           CHAR(36)     NOT NULL COMMENT 'Guid.Empty if the user is not set',
    `savingDate`       DATETIME     NOT NULL COMMENT 'UTC, to the second (earlier versions saved the local time of the saving machine)',
    `networkStructure` TEXT         NOT NULL COMMENT 'networkStructureInfo of BackupMemory, free text',
    `iterations`       INT          NOT NULL COMMENT 'training iterations done before the saving',
    PRIMARY KEY (`id`),
    KEY `ix_networks_userId` (`userId`)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS `layers` (
    `id`        CHAR(36) NOT NULL,
    `userId`    CHAR(36) NOT NULL,
    `networkId` CHAR(36) NOT NULL,
    `number`    INT      NOT NULL COMMENT 'from 0, the first hidden layer',
    PRIMARY KEY (`id`),
    UNIQUE KEY `ux_layers_networkId_number` (`networkId`, `number`),
    CONSTRAINT `fk_layers_network` FOREIGN KEY (`networkId`) REFERENCES `networks` (`id`)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS `neurons` (
    `id`           CHAR(36) NOT NULL,
    `userId`       CHAR(36) NOT NULL,
    `layerId`      CHAR(36) NOT NULL,
    `number`       INT      NOT NULL COMMENT 'from 0 in the layer',
    `offsetValue`  DOUBLE   NOT NULL COMMENT 'bias b = offsetValue * offsetWeight',
    `offsetWeight` DOUBLE   NOT NULL,
    PRIMARY KEY (`id`),
    UNIQUE KEY `ux_neurons_layerId_number` (`layerId`, `number`),
    CONSTRAINT `fk_neurons_layer` FOREIGN KEY (`layerId`) REFERENCES `layers` (`id`)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS `weights` (
    `id`       CHAR(36) NOT NULL,
    `userId`   CHAR(36) NOT NULL,
    `neuronId` CHAR(36) NOT NULL,
    `number`   INT      NOT NULL COMMENT 'from 0, the number of the input of the neuron',
    `value`    DOUBLE   NOT NULL,
    PRIMARY KEY (`id`),
    UNIQUE KEY `ux_weights_neuronId_number` (`neuronId`, `number`),
    CONSTRAINT `fk_weights_neuron` FOREIGN KEY (`neuronId`) REFERENCES `neurons` (`id`)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;
