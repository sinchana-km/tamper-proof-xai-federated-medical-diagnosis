// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract AuditLog {
    struct ModelRecord {
        uint256 round;
        string hospitalId;
        string weightHash;
        uint256 timestamp;
        bool verified;
    }

    struct ConsentRecord {
        string patientIdHash;
        string hospitalId;
        bool granted;
        uint256 timestamp;
    }

    ModelRecord[] public modelLogs;
    mapping(string => ConsentRecord) public patientConsents;
    mapping(string => string) public latestHashes;

    event ModelHashLogged(uint256 indexed round, string hospitalId, string weightHash, uint256 timestamp);
    event ConsentRecorded(string indexed patientIdHash, string hospitalId, bool granted, uint256 timestamp);

    function logModelUpdate(uint256 _round, string memory _hospitalId, string memory _weightHash) public {
        modelLogs.push(ModelRecord({
            round: _round,
            hospitalId: _hospitalId,
            weightHash: _weightHash,
            timestamp: block.timestamp,
            verified: true
        }));
        string memory key = string(abi.encodePacked(_hospitalId, "_", uint2str(_round)));
        latestHashes[key] = _weightHash;
        emit ModelHashLogged(_round, _hospitalId, _weightHash, block.timestamp);
    }

    function verifyModelHash(uint256 _round, string memory _hospitalId, string memory _candidateHash) public view returns (bool) {
        string memory key = string(abi.encodePacked(_hospitalId, "_", uint2str(_round)));
        return keccak256(abi.encodePacked(latestHashes[key])) == keccak256(abi.encodePacked(_candidateHash));
    }

    function setConsent(string memory _patientIdHash, string memory _hospitalId, bool _granted) public {
        patientConsents[_patientIdHash] = ConsentRecord({
            patientIdHash: _patientIdHash,
            hospitalId: _hospitalId,
            granted: _granted,
            timestamp: block.timestamp
        });
        emit ConsentRecorded(_patientIdHash, _hospitalId, _granted, block.timestamp);
    }

    function getLogsCount() public view returns (uint256) {
        return modelLogs.length;
    }

    function uint2str(uint256 _i) internal pure returns (string memory) {
        if (_i == 0) return "0";
        uint256 j = _i;
        uint256 len;
        while (j != 0) {
            len++;
            j /= 10;
        }
        bytes memory bstr = new bytes(len);
        uint256 k = len;
        while (_i != 0) {
            k = k - 1;
            uint8 temp = (48 + uint8(_i - (_i / 10) * 10));
            bytes1 b1 = bytes1(temp);
            bstr[k] = b1;
            _i /= 10;
        }
        return string(bstr);
    }
}
